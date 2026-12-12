import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { SelectiveLab } from "./selective-lab";
import { ResearchExplorer } from "./research-explorer";

describe("selective research controls", () => {
  it("plans exact tensor selections and prevents an empty command", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    render(<SelectiveLab />);
    expect(screen.getByTestId("selected-tensor-count")).toHaveTextContent("4 / 219");
    expect(screen.getByText("1.89", { exact: false })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^Layer 10$/ }));
    expect(screen.getByTestId("selected-tensor-count")).toHaveTextContent("2 / 219");
    await user.click(screen.getByRole("checkbox", { name: "o_proj" }));
    expect(screen.getByTestId("selected-tensor-count")).toHaveTextContent("1 / 219");
    await user.selectOptions(screen.getByLabelText("Operator"), "norm-preserving");
    await user.click(screen.getByRole("button", { name: "Copy edit commands" }));
    expect(writeText.mock.calls[0][0]).toContain("--layers 11 --modules down_proj");
    expect(writeText.mock.calls[0][0]).toContain("--mode norm-preserving");
    await user.click(screen.getByRole("button", { name: "Clear layers" }));
    expect(screen.getByRole("button", { name: "Copy edit commands" })).toBeDisabled();
  });

  it("labels paper references separately from implemented methods", async () => {
    const user = userEvent.setup(); render(<SelectiveLab />);
    await user.click(screen.getByRole("tab", { name: "Understand the methods" }));
    const panel = screen.getByRole("tabpanel");
    expect(within(panel).getByRole("heading", { name: "LoMC" })).toBeVisible();
    expect(within(panel).getByText(/not a dense MiniCPM reproduction/)).toBeInTheDocument();
    expect(within(panel).getByText(/This is not LoRA/)).toBeInTheDocument();
  });

  it("exposes preserved snapshots and the latest reviewed paper versions", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    render(<ResearchExplorer />);
    await user.selectOptions(screen.getByLabelText("Catalog snapshot"), "2026-10-05");
    expect(screen.getByText(/8 papers match/)).toBeInTheDocument();
    await user.type(screen.getByLabelText(/Search titles/), "Kernelized");
    expect(screen.getByText(/1 paper match/)).toBeInTheDocument();
    expect(screen.getByText(/do not establish a universally superior/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Primary record" })).toHaveAttribute("href", "https://arxiv.org/abs/2610.01062v1");
    await user.click(screen.getByRole("button", { name: "Copy citation for 2610.01062" }));
    expect(writeText.mock.calls[0][0]).toContain("https://arxiv.org/abs/2610.01062v1");
    expect(screen.getByRole("link", { name: "Huihui evidence guide" })).toHaveAttribute("href", expect.stringContaining("handbook/docs/tools/huihui-ai/"));
    const search = screen.getByLabelText(/Search titles/);
    await user.clear(search);
    await user.selectOptions(screen.getByLabelText("Catalog snapshot"), "2026-11-18");
    expect(screen.getByText(/8 papers match/)).toBeInTheDocument();
    await user.type(search, "2611.20148");
    expect(screen.getByRole("heading", { name: /^Centered Ablation/ })).toBeVisible();
    expect(screen.getByRole("link", { name: "Primary record" })).toHaveAttribute("href", "https://arxiv.org/abs/2611.20148v1");
    await user.clear(search);
    await user.selectOptions(screen.getByLabelText("Catalog snapshot"), "2026-12-11");
    expect(screen.getByText(/14 papers match/)).toBeInTheDocument();
    await user.type(search, "2612.11053");
    expect(screen.getByRole("link", { name: "Primary record" })).toHaveAttribute("href", "https://arxiv.org/abs/2612.11053v2");
    await user.click(screen.getByRole("button", { name: "Copy citation for 2612.11053" }));
    expect(writeText.mock.calls.at(-1)?.[0]).toContain("https://arxiv.org/abs/2612.11053v2");
    expect(screen.getByRole("link", { name: "Open annotated paper map" })).toHaveAttribute("href", expect.stringContaining("handbook/docs/research-december-2026/"));
  });

  it("preserves the August snapshot and compares versioned new references", async () => {
    const user = userEvent.setup(); render(<ResearchExplorer />);
    expect(screen.getByText(/94 papers match/)).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Catalog snapshot"), "2026-08-23");
    expect(screen.getByText(/50 papers match/)).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Catalog snapshot"), "2026-09-22");
    expect(screen.getByText(/14 papers match/)).toBeInTheDocument();
    await user.type(screen.getByLabelText(/Search titles/), "2609.16204");
    await user.click(screen.getByRole("button", { name: "Compare 2609.16204" }));
    expect(screen.getByRole("heading", { name: "Compare research scope (1/3)" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Clear comparison" }));
    expect(screen.queryByRole("heading", { name: /Compare research scope/ })).not.toBeInTheDocument();
  });
});
