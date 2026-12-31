import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const fixtures = resolve(import.meta.dirname, "../../backend/tests/fixtures");
const PHOTO = `${fixtures}/astronaut.png`;
const CLIP = `${fixtures}/03-01-08-02-02-02-24.wav`;

/** Keeps every stream the page opens, so a test can check the device was really released. */
async function watchStreams(page: Page) {
  await page.addInitScript(() => {
    const streams: MediaStream[] = [];
    Object.assign(window, { streams });
    const original = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (c) => {
      const stream = await original(c);
      streams.push(stream);
      return stream;
    };
  });
  return () => page.evaluate(() => (window as unknown as { streams: MediaStream[] }).streams.flatMap((s) => s.getTracks().map((t) => t.readyState)));
}

async function fillScores(page: Page, values: [number, number, number]) {
  for (const [i, name] of ["Depression score", "Anxiety score", "Stress score"].entries()) await page.getByRole("textbox", { name }).fill(String(values[i]));
}

test("live camera: consent, readings, one request at a time, explain, release", async ({ page }) => {
  const tracks = await watchStreams(page);
  let open = 0;
  let most = 0;
  let sent = 0;
  page.on("request", (r) => { if (r.url().endsWith("/predict/face")) { sent++; most = Math.max(most, ++open); } });
  page.on("requestfinished", (r) => { if (r.url().endsWith("/predict/face")) open--; });
  await page.goto("/face");
  await page.getByRole("button", { name: "Start camera" }).click();
  await expect(page.getByRole("dialog")).toContainText("Use your camera?");
  expect(await tracks()).toEqual([]); // nothing starts before consent
  await page.getByRole("button", { name: "Allow camera" }).click();
  await expect(page.getByText("Camera on")).toBeVisible();
  await expect(page.getByTestId("reading")).toBeVisible();
  await expect(page.getByTestId("face-box")).toBeVisible();
  await page.waitForTimeout(3000);
  expect(sent).toBeGreaterThan(3);
  expect(most).toBe(1);
  await page.getByRole("button", { name: "Stop camera" }).click();
  await expect(page.getByText("Camera on")).toBeHidden();
  expect(await tracks()).toEqual(["ended"]);
  await page.getByRole("button", { name: "Show what influenced this" }).click();
  await expect(page.getByText(/does not show whether the prediction is right/)).toBeVisible();
});

test("leaving the screen turns the camera off", async ({ page }) => {
  const tracks = await watchStreams(page);
  await page.goto("/face");
  await page.getByRole("button", { name: "Start camera" }).click();
  await page.getByRole("button", { name: "Allow camera" }).click();
  await expect(page.getByTestId("reading")).toBeVisible();
  await page.getByRole("navigation", { name: "Main", exact: true }).getByRole("link", { name: "About" }).click();
  await expect(page.getByRole("heading", { name: "About" })).toBeVisible();
  expect(await tracks()).toEqual(["ended"]);
});

test("photo upload, and a picture without a face", async ({ page }) => {
  await page.goto("/face");
  await page.locator("input[type=file]").setInputFiles(PHOTO);
  await expect(page.getByTestId("reading")).toBeVisible();
  const blank = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 300;
    canvas.getContext("2d")?.fillRect(0, 0, 300, 300);
    return canvas.toDataURL("image/png").split(",")[1] ?? "";
  });
  await page.locator("input[type=file]").setInputFiles({ name: "blank.png", mimeType: "image/png", buffer: Buffer.from(blank, "base64") });
  await expect(page.getByRole("alert")).toContainText("No face found");
  await expect(page.getByTestId("reading")).toBeHidden();
});

test("microphone recording becomes a reading, and the microphone is released", async ({ page }) => {
  const tracks = await watchStreams(page);
  await page.goto("/voice");
  await page.getByRole("button", { name: "Record" }).click();
  await page.getByRole("button", { name: "Allow microphone" }).click();
  await expect(page.getByText("Microphone on")).toBeVisible();
  await page.waitForTimeout(4000);
  const response = page.waitForResponse("**/predict/voice");
  await page.getByRole("button", { name: "Stop recording" }).click();
  expect((await response).status()).toBe(200); // the server refuses WebM, so this proves the WAV conversion
  await expect(page.getByTestId("reading")).toBeVisible();
  await expect(page.getByRole("img", { name: "Waveform of the clip" })).toBeVisible();
  expect(await tracks()).toEqual(["ended"]);
});

test("uploaded clip gives the known answer and lands in history", async ({ page }) => {
  await page.goto("/voice");
  await page.locator("input[type=file]").setInputFiles(CLIP);
  await expect(page.getByTestId("reading")).toContainText("Surprised");
  await expect(page.getByTestId("reading")).toContainText("93%");
  await page.goto("/history");
  await expect(page.getByRole("cell", { name: "Surprised" })).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export CSV" }).click();
  const csv = readFileSync(await (await download).path(), "utf8");
  expect(csv).toContain('"voice","surprised"');
  await page.getByRole("button", { name: "Delete all" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Delete all" }).click();
  await expect(page.getByText("No results yet")).toBeVisible();
});

test("stress check validates, explains and offers support", async ({ page }) => {
  await page.goto("/stress");
  await page.getByRole("button", { name: "Check stress level" }).click();
  await expect(page.getByText("Enter a value")).toHaveCount(3);
  await expect(page.getByRole("textbox", { name: "Depression score" })).toBeFocused();
  await fillScores(page, [99, 3, 4]);
  await page.getByRole("button", { name: "Check stress level" }).click();
  await expect(page.getByText("Enter a number from 0 to 35")).toBeVisible();
  await fillScores(page, [34, 23, 38]);
  await page.getByRole("button", { name: "Check stress level" }).click();
  await expect(page.getByTestId("reading")).toContainText("Severe stress");
  await expect(page.getByRole("complementary", { name: "Support" })).toContainText("14416");
  await expect(page.getByText("18 values filled in with the training average")).toBeVisible();
});

test("combined flow keeps stress separate from the emotion", async ({ page }) => {
  await page.goto("/combined");
  await page.locator("input[type=file]").setInputFiles(PHOTO);
  await page.getByRole("button", { name: "Next: voice" }).click();
  await page.locator("input[type=file]").setInputFiles(CLIP);
  await page.getByRole("button", { name: "Next: stress check" }).click();
  await fillScores(page, [2, 2, 2]);
  await page.getByRole("button", { name: "Add and see result" }).click();
  await expect(page.getByText("Experimental, not yet validated")).toBeVisible();
  await expect(page.getByText("Weight of each signal")).toBeVisible();
  await expect(page.getByText("Not part of the emotion result")).toBeVisible();
  await expect(page.getByTestId("reading")).toHaveCount(2);
});

test("combined with only a voice says single signal", async ({ page }) => {
  await page.goto("/combined");
  await page.getByRole("button", { name: "Skip face" }).click();
  await page.locator("input[type=file]").setInputFiles(CLIP);
  await page.getByRole("button", { name: "Next: stress check" }).click();
  await page.getByRole("button", { name: "Skip and see result" }).click();
  await expect(page.getByText("Single signal")).toBeVisible();
  await expect(page.getByTestId("reading")).toContainText("93%");
});

test("blocked permission is explained", async ({ page }) => {
  await page.addInitScript(() => { navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException("", "NotAllowedError")); });
  await page.goto("/face");
  await page.getByRole("button", { name: "Start camera" }).click();
  await page.getByRole("button", { name: "Allow camera" }).click();
  await expect(page.getByText("Camera access is blocked")).toBeVisible();
  await page.goto("/voice");
  await page.getByRole("button", { name: "Record" }).click();
  await page.getByRole("button", { name: "Allow microphone" }).click();
  await expect(page.getByText("Microphone access is blocked")).toBeVisible();
});

test("a stopped server shows an error, not a made-up result", async ({ page }) => {
  await page.goto("/voice");
  await page.route("**/api/v1/**", (route) => route.abort());
  await page.locator("input[type=file]").setInputFiles(CLIP);
  await expect(page.getByRole("alert")).toContainText("Server not reachable");
});

test("command menu and theme work from the keyboard and survive a reload", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("All models ready").first()).toBeVisible();
  await page.keyboard.press("Control+k");
  await page.keyboard.type("performance");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: "Model performance" })).toBeVisible();
  await expect(page.getByText("Reported earlier, not reproduced", { exact: true })).toHaveCount(2);
  await page.keyboard.press("Control+k");
  await page.keyboard.type("theme");
  await page.keyboard.press("Enter");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await expect(page.getByRole("heading", { name: "Model performance" })).toBeVisible();
});
