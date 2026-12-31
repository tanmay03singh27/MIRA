import { defineConfig } from "@playwright/test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const venv = resolve(root, ".venv/Scripts/python.exe");
const python = process.env.MIRA_PYTHON ?? (existsSync(venv) ? venv : "python");
const PORT = 8765;

export default defineConfig({
  testDir: "e2e",
  fullyParallel: true,
  workers: 5,
  timeout: 45_000,
  expect: { timeout: 15_000 },
  forbidOnly: Boolean(process.env.CI),
  reporter: "list",
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    trace: "retain-on-failure",
    launchOptions: {
      args: [
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        `--use-file-for-fake-video-capture=${resolve(import.meta.dirname, "e2e/fixtures/face.mjpeg")}`,
        `--use-file-for-fake-audio-capture=${resolve(root, "backend/tests/fixtures/03-01-08-02-02-02-24.wav")}`,
      ],
    },
  },
  // The real server with the real models. Run "npm run build" first.
  webServer: {
    command: `"${python}" -m uvicorn backend.app.main:app --port ${PORT}`,
    cwd: root, url: `http://127.0.0.1:${PORT}/api/v1/health`, timeout: 90_000,
    env: { MIRA_RATE_LIMIT_PER_MINUTE: "100000" },
  },
});
