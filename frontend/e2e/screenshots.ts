/** Takes the README pictures from the running app: npm run screenshots (server on port 8000, or set MIRA_URL). */
import { chromium, type Page } from "@playwright/test";
import { resolve } from "node:path";

const url = process.env.MIRA_URL ?? "http://127.0.0.1:8000";
const out = resolve(import.meta.dirname, "../../docs/screenshots");
const fixtures = resolve(import.meta.dirname, "../../backend/tests/fixtures");
const PHOTO = `${fixtures}/astronaut.png`;
const CLIP = `${fixtures}/03-01-08-02-02-02-24.wav`;

const browser = await chromium.launch({
  args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-video-capture=${resolve(import.meta.dirname, "fixtures/face.mjpeg")}`],
});
const shot = async (page: Page, name: string) => {
  const before = page.viewportSize() ?? { width: 1280, height: 800 };
  // Grow the window instead of using fullPage, which cuts sticky bars off at the old height.
  const height = await page.evaluate(() => document.documentElement.scrollHeight);
  await page.setViewportSize({ width: before.width, height: Math.max(before.height, height) });
  await page.waitForTimeout(400);
  await page.screenshot({ path: `${out}/${name}.png` });
  await page.setViewportSize(before);
};

const context = await browser.newContext({ baseURL: url, viewport: { width: 1280, height: 800 }, reducedMotion: "reduce" });
const page = await context.newPage();
await page.goto("/voice");
await page.locator("input[type=file]").setInputFiles(CLIP);
await page.getByTestId("reading").waitFor();
await shot(page, "voice");

await page.goto("/face");
await page.getByRole("button", { name: "Start camera" }).click();
await page.getByRole("button", { name: "Allow camera" }).click();
await page.getByTestId("reading").waitFor();
await page.waitForTimeout(8000);
await shot(page, "face-live");
await page.getByRole("button", { name: "Stop camera" }).click();
await page.getByRole("button", { name: "Show what influenced this" }).click();
await page.getByText(/does not show whether/).waitFor();
await shot(page, "face-explained");

await page.goto("/stress");
for (const [name, value] of [["Depression score", "14"], ["Anxiety score", "9"], ["Stress score", "26"]] as const) await page.getByRole("textbox", { name }).fill(value);
await page.getByRole("button", { name: "Check stress level" }).click();
await page.getByTestId("reading").waitFor();
await shot(page, "stress");

await page.goto("/combined");
await page.locator("input[type=file]").setInputFiles(PHOTO);
await page.getByRole("button", { name: "Next: voice" }).click();
await page.locator("input[type=file]").setInputFiles(CLIP);
await page.getByRole("button", { name: "Next: stress check" }).click();
await page.getByRole("button", { name: "Skip and see result" }).click();
await page.getByText("Weight of each signal").waitFor();
await shot(page, "combined");

for (const [path, name] of [["/", "overview"], ["/performance", "performance"], ["/history", "history"], ["/how", "how-it-works"], ["/about", "about"], ["/settings", "settings"]] as const) {
  await page.goto(path);
  await page.waitForLoadState("networkidle");
  await shot(page, name);
}
await page.evaluate(() => localStorage.setItem("mira.settings", JSON.stringify({ theme: "light" })));
await page.goto("/history");
await shot(page, "history-light");
await page.setViewportSize({ width: 375, height: 812 });
await page.goto("/");
await shot(page, "overview-mobile-light");
await browser.close();
