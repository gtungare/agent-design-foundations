// Runs the model in the background so the page stays responsive.
import { readSafetensors, Model, generate } from "./model.js";

const ready = (async () => {
  const [config, weights] = await Promise.all([
    fetch("config.json").then((r) => r.json()),
    fetch("model.safetensors").then((r) => r.arrayBuffer()),
  ]);
  return new Model(config, readSafetensors(weights));
})();

ready.then((m) => postMessage({ type: "ready", window: m.c.window_size }))
     .catch((e) => postMessage({ type: "error", message: String(e) }));

onmessage = async ({ data }) => {
  const model = await ready;
  const t0 = performance.now();
  let last = 0;
  const ids = generate(model, data.prompt, data.length, {
    useCache: data.useCache, temperature: data.temperature, seed: data.seed,
    onStep: (n) => {
      const now = performance.now();
      if (now - last > 100 || n === data.length) { last = now; postMessage({ type: "progress", n, total: data.length }); }
    },
  });
  postMessage({ type: "done", useCache: data.useCache, ids, ms: performance.now() - t0 });
};
