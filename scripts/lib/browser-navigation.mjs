/** Navigate through the browser, then wait for a settled document.
 * Keeping navigation and the idle check separate avoids depending on the
 * combined DevTools Page.navigate/lifecycle timing of a Chromium version.
 */
export async function navigateBrowser(page, destination, concurrency = 0) {
  const url = new URL(destination);
  if (!["http:", "https:"].includes(url.protocol))
    throw new Error("Audit navigation requires an HTTP(S) URL");
  // A fresh Windows Chromium page can abort its first loopback request
  // during startup. Give its initial blank document a quiet network window
  // before the single request. Keep every request failure visible to audit.
  if (["127.0.0.1", "[::1]", "localhost"].includes(url.hostname) &&
      page.url() === "about:blank") {
    await page.waitForNetworkIdle({ idleTime: 500, timeout: 5_000 });
  }
  const response = await page.goto(url.href, { waitUntil: "load", timeout: 45_000 });
  await page.waitForNetworkIdle({
    idleTime: 500,
    concurrency,
    timeout: 45_000,
  });
  return response;
}

/** Dismiss a modal before interacting with the page underneath it. */
export async function dismissBrowserDialog(page, selector) {
  await page.keyboard.press("Escape");
  // Radix can retain the closing portal and its pointer lock after Escape.
  // Wait for both before a fast subsequent click can hit the page underneath.
  await page.waitForSelector(selector, { hidden: true });
  await page.waitForFunction(
    () => getComputedStyle(document.body).pointerEvents !== "none",
  );
}
