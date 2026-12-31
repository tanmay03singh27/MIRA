import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const SCREENS = ["/", "/face", "/voice", "/stress", "/combined", "/performance", "/history", "/how", "/about", "/settings"];
const probabilities = { angry: 0.05, disgust: 0.05, fear: 0.1, happy: 0.5, neutral: 0.1, sad: 0.1, surprise: 0.1 };
// Layout and accessibility only: one stored row so the History screen has something to lay out.
const row = { id: "1", at: "2026-01-01T10:00:00Z", kind: "face", label: "happy", confidence: 0.5, probabilities, emotions: probabilities, note: "layout test" };

for (const theme of ["dark", "light"]) {
  for (const path of SCREENS) {
    test(`${path} in ${theme}: accessible, no overflow, no console errors`, async ({ page }) => {
      const problems: string[] = [];
      page.on("console", (m) => { if (m.type() === "error") problems.push(m.text()); });
      page.on("pageerror", (e) => problems.push(e.message));
      await page.emulateMedia({ reducedMotion: "reduce" });
      await page.addInitScript(([t, r]) => {
        localStorage.setItem("mira.settings", JSON.stringify({ theme: t }));
        localStorage.setItem("mira.history", JSON.stringify([r]));
      }, [theme, row] as const);
      await page.goto(path);
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      await page.waitForLoadState("networkidle");
      for (const width of [375, 768, 1440]) {
        await page.setViewportSize({ width, height: 900 });
        expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), `overflow at ${width}`).toBeLessThanOrEqual(0);
        const { violations } = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]).analyze();
        expect(violations.map((v) => `${width}: ${v.id} ${v.nodes.map((n) => n.target.join(" ")).join(" | ")}`)).toEqual([]);
      }
      expect(problems).toEqual([]);
    });
  }
}
