import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "e2e",
  timeout: 60_000,
  expect: { timeout: 30_000 }, // a slow machine needs a while to start the models
  fullyParallel: true,
  workers: 2, // each page starts up to four workers of its own
  forbidOnly: !!process.env.CI,
  // E2E_CHANNEL=msedge uses the installed Edge instead of a downloaded Chromium.
  use: { baseURL: "http://localhost:5241", channel: process.env.E2E_CHANNEL, trace: "retain-on-failure" },
  webServer: { command: "npm run preview", url: "http://localhost:5241", reuseExistingServer: !process.env.CI },
});
