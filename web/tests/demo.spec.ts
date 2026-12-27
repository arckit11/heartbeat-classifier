import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { gzipSync } from "node:zlib";
import { expect, test, type Page } from "@playwright/test";

type Scores = Record<string, Record<"m2" | "m3", number[][]>>;
const read = (path: string): unknown => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
// What ONNX Runtime gave in Python for the same clips.
const expected = read("expected.json") as Scores;
const clips = read("../public/clips/index.json") as { id: string; title: string }[];

const ready = (page: Page, clip: string, model: string) =>
  expect(page.locator(`main[data-ready="${clip}:${model}"]`)).toBeVisible({ timeout: 30_000 });

const card = (page: Page, id: string) =>
  page.getByRole("radio", { name: new RegExp(`^${clips.find((c) => c.id === id)!.title}`) });

async function scoresOnPage(page: Page): Promise<number[][]> {
  return page.locator(".beat").evaluateAll((buttons) =>
    buttons.map((b) => JSON.parse((b as HTMLElement).dataset["scores"]!) as number[]),
  );
}

function expectClose(actual: number[][], wanted: number[][]): void {
  expect(actual.length).toBe(wanted.length);
  actual.forEach((row, i) => row.forEach((v, k) => expect(Math.abs(v - wanted[i]![k]!)).toBeLessThan(0.001)));
}

const problems = new WeakMap<Page, string[]>();

test.beforeEach(async ({ page }) => {
  const seen: string[] = [];
  problems.set(page, seen);
  page.on("pageerror", (e) => seen.push(e.message));
  page.on("console", (m) => m.type() === "error" && seen.push(m.text()));
  page.on("response", (r) => r.status() >= 400 && seen.push(`${r.status()} ${r.url()}`));
  await page.goto("/");
  await ready(page, clips[0]!.id, "m3");
});

test.afterEach(async ({ page }) => {
  expect(problems.get(page)).toEqual([]);
});

for (const clip of clips) {
  test(`${clip.id}: opens, shows a clicked beat, and switches model`, async ({ page }, info) => {
    await card(page, clip.id).check();
    await ready(page, clip.id, "m3");
    expectClose(await scoresOnPage(page), expected[clip.id]!.m3);

    await page.locator('.beat[data-beat="2"]').click();
    await expect(page.locator("#detail h2")).toContainText("Beat 3 of");
    await expect(page.locator("#detail")).toContainText("Class scores");
    await expect(page.locator("#detail")).toContainText("after the previous beat");

    await page.getByLabel("Shape only").check();
    await ready(page, clip.id, "m2");
    expectClose(await scoresOnPage(page), expected[clip.id]!.m2);
    await expect(page.locator("#summary")).toContainText("Shape only:");
    // The same beat stays selected across the switch.
    await expect(page.locator("#detail h2")).toContainText("Beat 3 of");

    await page.getByLabel("With nearby beats and timing").check();
    await ready(page, clip.id, "m3");
    await page.screenshot({ path: `screenshots/${info.project.name}-${clip.id}.png`, fullPage: true });
  });
}

test("every mistake is marked by more than colour", async ({ page }) => {
  await card(page, "mistakes").check();
  await ready(page, "mistakes", "m3");
  const wrong = page.locator(".beat.wrong");
  expect(await wrong.count()).toBeGreaterThan(0);
  await expect(wrong.first().locator(".cross")).toHaveText("✕");
  await expect(wrong.first()).toHaveAttribute("aria-label", /Mistake\./);
  await expect(page.locator(".beat:not(.wrong) .cross").first()).toHaveText("");
});

test("beats can be reached and chosen by keyboard", async ({ page }) => {
  await expect(page.locator('.beat[tabindex="0"]')).toHaveCount(1);
  await page.locator('.beat[data-beat="0"]').focus();
  await page.keyboard.press("Enter");
  await page.keyboard.press("ArrowRight");
  await expect(page.locator('.beat[data-beat="1"]')).toBeFocused();
  await expect(page.locator("#detail h2")).toContainText("Beat 2 of");
  await page.keyboard.press("End");
  const count = await page.locator(".beat").count();
  await expect(page.locator("#detail h2")).toContainText(`Beat ${count} of`);
  // One Tab leaves the trace: the other beats are not Tab stops.
  await page.keyboard.press("Tab");
  await expect(page.locator(".beat:focus")).toHaveCount(0);
});

test("a clicked beat's result is on screen without scrolling", async ({ page }, info) => {
  await page.locator('.beat[data-beat="2"]').click();
  const before = await page.evaluate(() => window.scrollY);
  await page.locator('.beat[data-beat="3"]').click();
  // Wide screens show the panel beside the trace, narrow ones a bar at the bottom.
  const wide = info.project.name === "desktop";
  const result = page.locator(wide ? "#detail .verdict" : "#picked");
  await expect(page.locator("#picked")).toContainText("Beat 4: model");
  await expect(page.locator("#detail h2")).toContainText("Beat 4 of");
  await expect(result).toBeInViewport({ ratio: 1 });
  expect(await page.evaluate(() => window.scrollY)).toBe(before);
  if (wide) return;

  await page.getByRole("link", { name: "See details" }).click();
  await expect(page.locator("#detail h2")).toBeInViewport();
});

test("play reveals the clip beat by beat, pauses, and ends on the full score", async ({ page }) => {
  await card(page, "supraventricular").check();
  await ready(page, "supraventricular", "m3");
  const full = await page.locator("#right").textContent();
  const beats = expected["supraventricular"]!.m3.length;

  await page.getByRole("button", { name: "Play" }).click();
  await expect(page.locator(".head:visible")).toHaveCount(1);
  // Part of the way: some beats counted, not all.
  await expect(page.locator("#of")).toHaveText(/^of [1-9]\d* right$/);
  await page.getByRole("button", { name: "Pause" }).click();
  await expect(page.locator("#summary")).toBeHidden(); // no final score yet
  const paused = await page.locator("#of").textContent();
  expect(Number(paused!.split(" ")[1])).toBeLessThan(beats);
  await page.waitForTimeout(400);
  await expect(page.locator("#of")).toHaveText(paused!);

  await page.getByRole("button", { name: "Play" }).click();
  await expect(page.locator("#of")).toHaveText(`of ${beats} right`, { timeout: 15_000 });
  await expect(page.locator(".head:visible")).toHaveCount(0);
  await expect(page.locator("#right")).toHaveText(full!);
  await expect(page.locator("#summary")).toBeVisible();
});

test("the reader can scroll away while it plays", async ({ page }) => {
  await page.getByRole("button", { name: "Play" }).click();
  await expect(page.locator(".head:visible")).toHaveCount(1);
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  const away = await page.evaluate(() => window.scrollY);
  await page.waitForTimeout(150); // several frames, less than a row
  expect(await page.evaluate(() => window.scrollY)).toBe(away);
});

test("choosing a beat while playing stops and shows the whole clip", async ({ page }) => {
  await page.getByRole("button", { name: "Play" }).click();
  await expect(page.locator(".head:visible")).toHaveCount(1);
  await page.locator('.beat[data-beat="1"]').click();
  await expect(page.locator(".head:visible")).toHaveCount(0);
  await expect(page.locator("#detail h2")).toContainText("Beat 2 of");
});

test("next mistake visits only mistakes, and is off when there are none", async ({ page }) => {
  const next = page.getByRole("button", { name: "Next mistake" });
  await card(page, "ventricular").check();
  await ready(page, "ventricular", "m3");
  await expect(next).toBeDisabled();
  await card(page, "supraventricular").check();
  await ready(page, "supraventricular", "m3");
  const wrong = await page.locator(".beat.wrong").count();
  const seen = new Set<string>();
  for (let k = 0; k < wrong; k++) {
    await next.click();
    await expect(page.locator('.beat[aria-pressed="true"]')).toHaveClass(/wrong/);
    seen.add((await page.locator("#detail h2").textContent())!);
  }
  expect(seen.size).toBe(wrong);
});

test("the address opens the same clip and model, and bad ones fall back", async ({ page }) => {
  await page.goto("/?clip=noisy&model=m2");
  await ready(page, "noisy", "m2");
  await expect(card(page, "noisy")).toBeChecked();
  await expect(page.getByLabel("Shape only")).toBeChecked();
  await page.goto("/?clip=nothing&model=nothing");
  await ready(page, clips[0]!.id, "m3");
});

test("the theme switches and is remembered", async ({ page }, info) => {
  await page.getByRole("button", { name: "Switch to the night theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "night");
  await page.goto("/?clip=supraventricular");
  await ready(page, "supraventricular", "m3");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "night");
  await page.screenshot({ path: `screenshots/${info.project.name}-night.png`, fullPage: true });
});

test("the page fits the screen and takes no uploads", async ({ page }) => {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  await expect(page.locator('input[type="file"]')).toHaveCount(0);
  await expect(page.locator("body")).toContainText("Not a medical device");
});

test("the whole site is under 5 MB as a compressed download", () => {
  const sizes = (folder: string): number[] =>
    readdirSync(folder).flatMap((name) => {
      const path = join(folder, name);
      return statSync(path).isDirectory() ? sizes(path) : [gzipSync(readFileSync(path), { level: 6 }).length];
    });
  const total = sizes("dist").reduce((a, b) => a + b, 0);
  console.log(`compressed site: ${(total / 1e6).toFixed(2)} MB`);
  expect(total).toBeLessThanOrEqual(5_000_000);
});
