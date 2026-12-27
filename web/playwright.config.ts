import { defineConfig } from "@playwright/test";

const URL = "http://localhost:4173";

// Runs against the built page, as GitHub Pages would serve it.
export default defineConfig({
  testDir: "tests",
  fullyParallel: true,
  use: { baseURL: URL },
  webServer: { command: "npm run preview", url: URL, reuseExistingServer: false },
  projects: [
    { name: "desktop", use: { viewport: { width: 1440, height: 900 } } },
    { name: "mobile", use: { viewport: { width: 375, height: 812 }, hasTouch: true } },
  ],
});
