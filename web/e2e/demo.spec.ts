import { expect, type Page, test as base } from "@playwright/test";

import { makePdf, makeRotatedPdf } from "./make-pdf.ts";

const UNANSWERED = "How do I bake sourdough bread?";

/** Every test also fails on an error in the console and on a request to another site. */
const test = base.extend<{ allowErrors: boolean; watch: void }>({
  allowErrors: [false, { option: true }],
  watch: [
    async ({ page, allowErrors }, use) => {
      const errors: string[] = [];
      const elsewhere: string[] = [];
      page.on("console", (message) => message.type() === "error" && errors.push(message.text()));
      page.on("pageerror", (error) => errors.push(error.message));
      page.on("request", (request) => {
        const url = new URL(request.url());
        if (url.protocol.startsWith("http") && url.host !== "localhost:5241") elsewhere.push(url.href);
      });
      await use();
      expect(elsewhere).toEqual([]);
      if (!allowErrors) expect(errors).toEqual([]);
    },
    { auto: true },
  ],
});

const results = (page: Page) => page.locator("#results button");
const title = (page: Page) => page.locator("#page-title");
const ready = (page: Page) => expect(page.locator("#status")).toContainText(/Found in|seems to answer/);
const ask = async (page: Page, question: string) => {
  await page.getByLabel("Your question").fill(question);
  await page.getByRole("button", { name: "Ask", exact: true }).click();
};
/** They stay on the way, as on a very slow connection. */
const holdModels = (page: Page) => page.route("**/models/**", () => {});

const HANDBOOK = makePdf(
  ["Welcome to the climbing club.", "This handbook explains how things work here."],
  ["The yearly membership fee is 30 euros and is due in March.", "Dogs have to wait outside, except for guide dogs."],
);
const handbook = { name: "handbook.pdf", mimeType: "application/pdf", buffer: HANDBOOK };

test("the first question is answered on the right page, before and after the models load", async ({ page }) => {
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route("**/models/**", async (route) => {
    await held;
    await route.continue();
  });
  await page.goto("/");
  await expect(page.locator("#status")).toContainText("Found by keywords.");
  await expect(title(page)).toHaveText("sentence-bert.pdf, page 3 of 11");
  await expect(page.locator(".marks .sentence").first()).toBeVisible();
  release();
  await ready(page);
  await expect(results(page)).toHaveCount(5);
  await expect(results(page).first()).toContainText("The default configuration is MEAN.");
  await expect(results(page).first()).toHaveAttribute("aria-current", "true");
});

test("finds by meaning, turns pages and keeps the question in the address", async ({ page }) => {
  await page.goto("/#q=What%20are%20the%20four%20functions%20of%20the%20AI%20RMF%20Core%3F");
  await ready(page);
  await expect(results(page).first()).toContainText("by meaning");
  await expect(title(page)).toHaveText("nist-ai-rmf.pdf, page 25 of 48");
  await page.getByRole("button", { name: "Next page" }).click();
  await expect(title(page)).toHaveText("nist-ai-rmf.pdf, page 26 of 48");
  await expect(page.locator(".marks i")).toHaveCount(0);
  await page.getByRole("button", { name: "Previous page" }).click();
  await expect(page.locator(".marks .sentence").first()).toBeVisible();
  await ask(page, "What does risk tolerance mean?");
  await expect(title(page)).toHaveText("nist-ai-rmf.pdf, page 12 of 48");
  expect(page.url()).toContain("#q=What%20does%20risk%20tolerance%20mean%3F");
});

test("says when the documents don't seem to have the answer", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: UNANSWERED }).click();
  await expect(page.locator("#status")).toContainText("Nothing in these documents seems to answer this.");
});

test("an added PDF is searched by meaning, marked in the right place and removed again", async ({ page }) => {
  await page.goto("/");
  await ready(page);
  await page.locator("#file").setInputFiles(handbook);
  await expect(title(page)).toHaveText("handbook.pdf, page 1 of 2");
  await expect(page.getByRole("checkbox", { name: "sentence-bert.pdf" })).not.toBeChecked();
  const item = page.locator("#documents li", { hasText: "handbook.pdf" });
  await expect(item).toContainText("2 pages");

  await ask(page, "How much does it cost to join?"); // shares no word with the passage
  await ready(page);
  await expect(results(page).first()).toContainText("membership fee is 30 euros");
  await expect(results(page).first()).toContainText("by meaning");
  await expect(title(page)).toHaveText("handbook.pdf, page 2 of 2");

  // The text starts at (50, 100) from the top left on a page of 600 x 800 points.
  const sheet = (await page.locator("#page").boundingBox())!;
  const mark = (await page.locator(".marks .sentence").first().boundingBox())!;
  const scale = sheet.width / 600;
  expect((mark.x - sheet.x) / scale).toBeGreaterThan(44);
  expect((mark.x - sheet.x) / scale).toBeLessThan(54);
  expect((mark.y - sheet.y) / scale).toBeGreaterThan(80);
  expect((mark.y + mark.height - sheet.y) / scale).toBeLessThan(110);

  await item.getByRole("button", { name: "Remove handbook.pdf" }).click();
  await expect(item).toHaveCount(0);
  await expect(page.getByRole("checkbox", { name: "sentence-bert.pdf" })).toBeChecked();
  await expect(results(page).first()).not.toContainText("handbook.pdf");
});

for (const degrees of [0, 90, 180, 270])
  test(`the passage is marked where it stands on a page rotated by ${degrees} degrees`, async ({ page }) => {
    await holdModels(page);
    await page.goto("/");
    const text = "The yearly membership fee is 30 euros and is due in March.";
    const buffer = makeRotatedPdf(degrees, [text, "Dogs have to wait outside, except for guide dogs."]);
    await page.locator("#file").setInputFiles({ name: "turned.pdf", mimeType: "application/pdf", buffer });
    await expect(title(page)).toHaveText("turned.pdf, page 1 of 1");
    await ask(page, "membership fee");
    const marks = page.locator(".marks .sentence");
    await expect(marks).toHaveCount(1);
    await page.waitForTimeout(500); // the marker has been drawn
    // Every dark pixel of the first line has to be under the mark: compare the ink inside it with the ink there is.
    const { inside, line } = await page.evaluate((degrees) => {
      const canvas = document.querySelector<HTMLCanvasElement>("#page canvas")!;
      const sheet = document.querySelector("#page")!.getBoundingClientRect();
      const mark = document.querySelector(".marks .sentence")!.getBoundingClientRect();
      const sharp = canvas.width / sheet.width;
      const { data } = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height);
      const [w, h] = degrees % 180 ? [800, 600] : [600, 800];
      let inside = 0;
      let line = 0;
      for (let y = 0; y < canvas.height; y++)
        for (let x = 0; x < canvas.width; x++) {
          if (data[(y * canvas.width + x) * 4] > 128) continue;
          // Back to the unrotated page: the first line is around 100 points from its top, the second 14 lower.
          const [px, py] = [(x / canvas.width) * w, (y / canvas.height) * h];
          const fromTop = { 0: py, 90: 800 - px, 180: 800 - py, 270: px }[degrees]!;
          if (fromTop > 104) continue;
          line++;
          const [cx, cy] = [x / sharp + sheet.left, y / sharp + sheet.top];
          if (cx >= mark.left && cx <= mark.right && cy >= mark.top && cy <= mark.bottom) inside++;
        }
      return { inside, line };
    }, degrees);
    expect(line).toBeGreaterThan(200);
    expect(inside / line).toBeGreaterThan(0.95);
  });

/** Reading a file takes until the test says so. */
const holdFiles = (page: Page) =>
  page.addInitScript(() => {
    const read = File.prototype.arrayBuffer;
    File.prototype.arrayBuffer = async function () {
      await new Promise((resolve) => addEventListener("go-on", resolve, { once: true }));
      return read.call(this);
    };
  });

test("a question typed while a file is still being read isn't lost", async ({ page }) => {
  await holdModels(page);
  await holdFiles(page);
  await page.goto("/");
  await expect(title(page)).toHaveText("sentence-bert.pdf, page 3 of 11");
  await page.locator("#file").setInputFiles(handbook);
  await page.getByLabel("Your question").fill("membership fee");
  await page.evaluate(() => dispatchEvent(new Event("go-on")));
  await expect(title(page)).toHaveText("handbook.pdf, page 1 of 2");
  await expect(page.getByLabel("Your question")).toHaveValue("membership fee");
});

test("a question asked while a file is still being read is answered from that file", async ({ page }) => {
  await holdModels(page);
  await holdFiles(page);
  await page.goto("/");
  await expect(title(page)).toHaveText("sentence-bert.pdf, page 3 of 11");
  await page.locator("#file").setInputFiles(handbook);
  await ask(page, "membership fee");
  await expect(title(page)).toContainText("nist-ai-rmf.pdf");
  await page.evaluate(() => dispatchEvent(new Event("go-on")));
  await expect(title(page)).toHaveText("handbook.pdf, page 2 of 2");
  await expect(page.getByLabel("Your question")).toHaveValue("membership fee");
});

test("a document that opens slowly doesn't replace the page asked for later", async ({ page }) => {
  await holdModels(page);
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route("**/samples/nist-ai-rmf.pdf", async (route) => {
    await held;
    await route.continue();
  });
  await page.goto("/");
  await expect(title(page)).toHaveText("sentence-bert.pdf, page 3 of 11");
  await ask(page, "What does risk tolerance mean?");
  await expect(results(page).first()).toContainText("nist-ai-rmf.pdf");
  await ask(page, "What is chain-of-thought prompting?");
  await expect(title(page)).toContainText("chain-of-thought.pdf");
  const opened = page.waitForResponse("**/samples/nist-ai-rmf.pdf");
  release();
  await (await opened).finished();
  await page.waitForTimeout(1000); // long enough to open and draw it
  await expect(title(page)).toContainText("chain-of-thought.pdf");
});

test("files that can't be used say why, and the rest goes on", async ({ page }) => {
  await holdModels(page);
  await page.goto("/");
  await page.locator("#file").setInputFiles([
    { name: "notes.pdf", mimeType: "application/pdf", buffer: Buffer.from("not a pdf") },
    { name: "scan.pdf", mimeType: "application/pdf", buffer: makePdf([]) },
    handbook,
  ]);
  await expect(page.getByRole("alert")).toContainText("notes.pdf was not added: it isn't a PDF, or it is damaged.");
  await expect(page.getByRole("alert")).toContainText("scan.pdf was not added: it has no text; a scanned document needs OCR first.");
  await ask(page, "membership fee");
  await expect(title(page)).toHaveText("handbook.pdf, page 2 of 2");
});

test.describe(() => {
  test.use({ allowErrors: true });

  test("without the models it still searches by keywords, and trying again helps", async ({ page }) => {
    await page.route("**/models/**", (route) => route.abort());
    await page.goto("/");
    await expect(page.locator("#status")).toContainText("The language models didn't load, so only keywords are used.");
    await ask(page, "risk tolerance");
    await expect(results(page).first()).toContainText("nist-ai-rmf.pdf");
    await page.unroute("**/models/**");
    await page.getByRole("button", { name: "Try again" }).click();
    await ready(page);
  });
});

test("the second visit downloads no model", async ({ page }) => {
  await page.goto("/");
  await ready(page);
  const fetched: string[] = [];
  page.on("request", (request) => /\/models\/|\.wasm/.test(request.url()) && fetched.push(request.url()));
  await page.reload();
  await ready(page);
  expect(fetched).toEqual([]);
});

test("no document chosen", async ({ page }) => {
  await holdModels(page);
  await page.route("**/samples/index.json", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 1000)); // as on a slow machine
    await route.continue();
  });
  await page.goto("/");
  await expect(page.getByRole("checkbox")).toHaveCount(4);
  for (const box of await page.getByRole("checkbox").all()) await box.uncheck();
  await expect(page.locator("#status")).toContainText("Choose a document to search in.");
  await expect(results(page)).toHaveCount(0);
});

for (const width of [320, 390, 900, 1440])
  test(`nothing is cut off at ${width} px`, async ({ page }) => {
    await holdModels(page);
    await page.setViewportSize({ width, height: 800 });
    await page.goto("/");
    await expect(page.locator(".marks .sentence").first()).toBeAttached();
    expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBe(0);
    expect(await page.evaluate(() => document.querySelector("#ask")!.scrollWidth - document.querySelector("#ask")!.clientWidth)).toBe(0);
    if (width < 900) {
      await results(page).nth(1).click();
      await expect(title(page)).toBeInViewport();
    }
  });
