import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { StressFeature } from "@/lib/api";
import { EMOTIONS, type Probabilities } from "@/lib/emotions";
import { Reading } from "./Results";
import { SignalTimeline } from "./SignalTimeline";
import { checkDraft, StressForm } from "./StressForm";

const features: StressFeature[] = [
  { name: "Depression_Score", label: "Depression score", low: 0, high: 35, unit: "", required: true },
  { name: "Sleep_Quality", label: "Sleep quality", low: 1, high: 5, unit: "", required: false },
];
const flat = Object.fromEntries(EMOTIONS.map((e) => [e, 1 / 7])) as Probabilities;

describe("stress form", () => {
  it("requires scores, checks ranges and leaves optional values out", () => {
    expect(checkDraft(features, {}).errors).toEqual({ Depression_Score: "Enter a value" });
    expect(checkDraft(features, { Depression_Score: "36" }).errors.Depression_Score).toMatch("0 to 35");
    expect(checkDraft(features, { Depression_Score: "0" })).toEqual({ values: { Depression_Score: 0 }, errors: {} });
  });
  it("does not submit until valid", async () => {
    const onSubmit = vi.fn();
    render(<StressForm features={features} submit="Go" onSubmit={onSubmit} />);
    await userEvent.click(screen.getByRole("button", { name: "Go" }));
    expect(screen.getByText("Enter a value")).toBeVisible();
    expect(onSubmit).not.toHaveBeenCalled();
    await userEvent.type(screen.getByRole("textbox", { name: /^Depression score/ }), "12");
    await userEvent.click(screen.getByRole("button", { name: "Go" }));
    expect(onSubmit).toHaveBeenCalledWith({ Depression_Score: 12 });
  });
});

describe("signal timeline", () => {
  it("names all seven emotions and can be read with the keyboard", () => {
    render(<SignalTimeline label="Test" from={0} to={6} samples={[{ start: 0, end: 3, probabilities: flat }, { start: 3, end: 6, probabilities: null }]} gapLabel="silent" />);
    expect(screen.getByText("Surprise")).toBeInTheDocument();
    const strip = screen.getByRole("group", { name: "Test" });
    fireEvent.keyDown(strip, { key: "ArrowLeft" });
    expect(screen.getByText(/3.0 s: silent/)).toBeInTheDocument();
    fireEvent.keyDown(strip, { key: "ArrowLeft" });
    expect(screen.getAllByText("14%")).toHaveLength(7);
  });
});

it("shows uncertain instead of forcing a label", () => {
  render(<Reading label="uncertain" topLabel="sad" confidence={0.2} />);
  expect(screen.getByText("Uncertain")).toBeVisible();
  expect(screen.getByText(/strongest score was sad/)).toBeVisible();
});
