/** Downloads the models into public/models, unless they are there already. A file whose content isn't the
 * expected one stops the build. */

import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

import { EMBEDDER, folder, type Model, RERANKER } from "../src/model-files.ts";

const sha256 = (data: Uint8Array) => createHash("sha256").update(data).digest("hex");

async function fetchModel(model: Model): Promise<void> {
  const target = join("public", folder(model));
  await mkdir(target, { recursive: true });
  for (const [name, file] of Object.entries(model.files)) {
    const path = join(target, name);
    const there = await readFile(path).catch(() => null);
    if (there && sha256(there) === file.sha256) continue;
    const url = `https://huggingface.co/${model.from}/resolve/${model.revision}/${file.path}`;
    console.log(`Downloading ${url} (${(file.bytes / 1e6).toFixed(1)} MB)`);
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    const data = new Uint8Array(await response.arrayBuffer());
    if (sha256(data) !== file.sha256) throw new Error(`${url} isn't the file that was tested.`);
    await writeFile(path, data);
  }
}

await Promise.all([fetchModel(EMBEDDER), fetchModel(RERANKER)]);
