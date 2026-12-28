import { parentPort, workerData } from "node:worker_threads";

import { answer, type ToWorker } from "../src/pool.ts";
import { loadModels } from "./models.ts";

const { embed, relevance } = await loadModels(workerData as string);
parentPort!.on("message", async (message: ToWorker) => parentPort!.postMessage(await answer(message, embed, relevance)));
parentPort!.postMessage("ready");
