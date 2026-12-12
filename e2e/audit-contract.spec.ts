import { test, expect, chromium } from "@playwright/test";
import { execFile } from "node:child_process";
import { createServer } from "node:http";
import { promisify } from "node:util";
import { readFile } from "node:fs/promises";
import path from "node:path";

// Match the production workflow: each standalone audit owns a browser and runs
// after the preceding one has closed it.
test.describe.configure({ mode: "serial" });

test("Puppeteer waits for a dismissed modal before clicking the page", async () => {
  const { default: puppeteer } = await import("puppeteer");
  const { dismissBrowserDialog } = await import("../scripts/lib/browser-navigation.mjs");
  const browser = await puppeteer.launch({
    headless: true,
    executablePath: chromium.executablePath(),
    args: process.env.CI ? ["--no-sandbox"] : [],
  });
  try {
    const page = await browser.newPage();
    await page.setContent(`
      <button id="menu" onclick="this.textContent = 'Navigation opened'">Open navigation</button>
      <div id="closing-dialog" role="dialog"
        style="position:fixed;inset:0;z-index:10;background:rgba(0,0,0,.2);pointer-events:auto"></div>
      <script>
        document.body.style.pointerEvents = 'none';
        document.addEventListener('keydown', event => {
          if (event.key !== 'Escape') return;
          setTimeout(() => {
            document.querySelector('#closing-dialog').remove();
            setTimeout(() => { document.body.style.pointerEvents = ''; }, 100);
          }, 600);
        });
      </script>
    `);
    await dismissBrowserDialog(page, "#closing-dialog");
    await page.click("#menu");
    expect(await page.$eval("#menu", element => element.textContent)).toBe("Navigation opened");
  } finally {
    await browser.close();
  }
});

test("the production Puppeteer audit accepts the built guide before deployment", async ({
  baseURL,
}, testInfo) => {
  // The script itself covers both viewports, so execute it once per suite.
  test.setTimeout(120_000);
  const output = testInfo.outputPath("puppeteer-predeploy");
  const expectedSha =
    process.env.EXPECTED_BUILD_SHA ??
    (process.env.PLAYWRIGHT_BASE_URL
      ? ""
      : process.env.VITE_BUILD_SHA || "local");
  const args = [
    "scripts/puppeteer-live-audit.mjs",
    "--url",
    baseURL!,
    "--out",
    output,
  ];
  if (expectedSha) args.push("--expected-sha", expectedSha);
  const result = await promisify(execFile)(process.execPath, args, {
    cwd: process.cwd(),
    env: {
      ...process.env,
      PUPPETEER_EXECUTABLE_PATH: chromium.executablePath(),
    },
    windowsHide: true,
    timeout: 110_000,
    maxBuffer: 2 * 1024 * 1024,
  });
  expect(result.stdout).toContain("Puppeteer live audit passed");
  const audit = JSON.parse(
    await readFile(path.join(output, "audit.json"), "utf8"),
  );
  expect(audit.ok).toBe(true);
  expect(audit.results).toHaveLength(2);
});

test("the production handbook audit verifies every built chapter before deployment", async ({
  baseURL,
  request,
}, testInfo) => {
  test.setTimeout(180_000);
  const output = testInfo.outputPath("handbook-predeploy");
  const args = [
    "scripts/audit-handbook-live.mjs",
    "--url",
    baseURL!,
    "--out",
    output,
  ];
  const expected =
    process.env.EXPECTED_BUILD_SHA ??
    (process.env.PLAYWRIGHT_BASE_URL
      ? ""
      : process.env.VITE_BUILD_SHA || "local");
  if (expected) args.push("--expected-sha", expected);
  const result = await promisify(execFile)(process.execPath, args, {
    cwd: process.cwd(),
    env: {
      ...process.env,
      PUPPETEER_EXECUTABLE_PATH: chromium.executablePath(),
    },
    windowsHide: true,
    timeout: 170_000,
    maxBuffer: 2 * 1024 * 1024,
  });
  expect(result.stdout).toContain("Handbook live audit passed");
  const audit = JSON.parse(
    await readFile(path.join(output, "audit.json"), "utf8"),
  );
  expect(audit.ok).toBe(true);
  expect(audit.browsers).toHaveLength(2);
  const deploymentResponse = await request.get(
    new URL("deployment-manifest.json", baseURL!).href,
  );
  expect(deploymentResponse.status()).toBe(200);
  const deployment = await deploymentResponse.json();
  const securityEntry = deployment.files.find(
    (file: { path: string }) => file.path === ".well-known/security.txt",
  );
  expect(securityEntry).toBeDefined();
  expect(audit.assets).toEqual([{ ...securityEntry, status: 200 }]);
});

const securityFailures = [
  {
    name: "missing manifest entry",
    mode: "missing-entry",
    message: ".well-known/security.txt: expected exactly one deployment manifest entry",
  },
  {
    name: "missing published file",
    mode: "missing-file",
    message: ".well-known/security.txt: HTTP 404",
  },
  {
    name: "truncated published file",
    mode: "truncated-file",
    message: ".well-known/security.txt: deployed byte length differs from the commit-bound artifact",
  },
  {
    name: "same-length tampered published file",
    mode: "tampered-file",
    message: ".well-known/security.txt: deployed bytes differ from the commit-bound artifact",
  },
] as const;

for (const scenario of securityFailures) {
  test(`the production handbook audit rejects a ${scenario.name} under the Pages base`, async ({
    baseURL,
    request,
  }, testInfo) => {
    const securityPath = ".well-known/security.txt";
    const deploymentResponse = await request.get(
      new URL("deployment-manifest.json", baseURL!).href,
    );
    const handbookResponse = await request.get(
      new URL("handbook/manifest.json", baseURL!).href,
    );
    const securityResponse = await request.get(
      new URL(securityPath, baseURL!).href,
    );
    for (const response of [deploymentResponse, handbookResponse, securityResponse])
      expect(response.status()).toBe(200);
    const deployment = await deploymentResponse.json();
    const securityBytes = await securityResponse.body();
    expect(securityBytes.byteLength).toBeGreaterThan(0);
    if (scenario.mode === "missing-entry")
      deployment.files = deployment.files.filter(
        (file: { path: string }) => file.path !== securityPath,
      );
    const servedSecurity = Buffer.from(
      scenario.mode === "truncated-file"
        ? securityBytes.subarray(0, -1)
        : securityBytes,
    );
    if (scenario.mode === "tampered-file") {
      servedSecurity[0] ^= 1;
      expect(servedSecurity.byteLength).toBe(securityBytes.byteLength);
    }
    // A non-root base catches accidental origin-root URLs in the audit.
    const prefix = "/Abliteration/";
    const fixtures = new Map<string, Buffer>([
      [`${prefix}deployment-manifest.json`, Buffer.from(JSON.stringify(deployment))],
      [`${prefix}handbook/manifest.json`, await handbookResponse.body()],
    ]);
    if (scenario.mode !== "missing-file")
      fixtures.set(`${prefix}${securityPath}`, servedSecurity);
    const server = createServer((incoming, response) => {
      const body = fixtures.get(incoming.url ?? "");
      response.writeHead(body ? 200 : 404);
      response.end(body ?? "Not found");
    });
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", resolve);
    });
    try {
      const address = server.address();
      if (!address || typeof address === "string")
        throw new Error("Audit fixture did not bind a TCP port");
      const output = testInfo.outputPath("handbook-rejected-asset");
      const result = await promisify(execFile)(process.execPath, [
        "scripts/audit-handbook-live.mjs",
        "--url", `http://127.0.0.1:${address.port}${prefix}`,
        "--expected-sha", deployment.commit,
        "--out", output,
      ], {
        cwd: process.cwd(),
        env: process.env,
        windowsHide: true,
        timeout: 20_000,
        maxBuffer: 2 * 1024 * 1024,
      }).then(
        () => ({ code: 0, stderr: "" }),
        (error: { code: number; stderr: string }) => ({
          code: error.code,
          stderr: error.stderr,
        }),
      );
      expect(result.code).toBe(1);
      expect(result.stderr).toContain(scenario.message);
      const audit = JSON.parse(
        await readFile(path.join(output, "audit.json"), "utf8"),
      );
      expect(audit.ok).toBe(false);
      expect(audit.errors.join("\n")).toContain(scenario.message);
      expect(audit.assets).toEqual([]);
      expect(audit.pages).toEqual([]);
      expect(audit.browsers).toEqual([]);
    } finally {
      server.closeAllConnections();
      await new Promise<void>((resolve, reject) =>
        server.close(error => error ? reject(error) : resolve()),
      );
    }
  });
}
