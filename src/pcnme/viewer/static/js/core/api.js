// Where the page gets its data. Two modes:
//   server  the JSON API of server.py or the export's serve.py (the default; the live kinds are polled)
//   static  the export's files read directly, for a host with no server (GitHub Pages). The export's root
//           index.html selects it with <meta name="pcnme-data" content="data/"> (export.py); only replays exist.

const DATA = document.querySelector('meta[name="pcnme-data"]')?.getAttribute("content") ?? null;

async function get(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

// A replay is stored gzipped. serve.py sends it with Content-Encoding: gzip, so the browser unzips it; a static
// host sends the bytes as they are, so the page unzips them (DecompressionStream). The gzip magic bytes tell which.
async function getGzipped(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return JSON.parse(new TextDecoder().decode(bytes));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return JSON.parse(await new Response(stream).text());
}

const q = encodeURIComponent;
const notHosted = async () => {
  throw new Error("live runs need the viewer started from the repo (uv run python view.py)");
};

const serverApi = {
  sources: () => get("/api/sources"),
  runs: (source) => get(`/api/runs?source=${q(source)}`),
  status: (source) => get(`/api/status?source=${q(source)}`),
  replay: (source, run) => get(`/api/replay?source=${q(source)}&run=${q(run)}`),
  liveRuns: (source) => get(`/api/live/runs?source=${q(source)}`),
  live: (source, run, since) => get(`/api/live?source=${q(source)}&run=${q(run)}&since=${since}`),
  trainingRuns: (source) => get(`/api/training/runs?source=${q(source)}`),
  training: (source, run) => get(`/api/training?source=${q(source)}&run=${q(run)}`),
};

const staticApi = {
  sources: () => get(`${DATA}sources.json`),
  runs: (source) => get(`${DATA}runs/${q(source)}.json`),
  status: (source) => get(`${DATA}status/${q(source)}.json`),
  replay: (source, run) => getGzipped(`${DATA}replay/${q(source)}/${q(run)}.json.gz`),
  liveRuns: notHosted,
  live: notHosted,
  trainingRuns: notHosted,
  training: notHosted,
};

export const api = DATA === null ? serverApi : staticApi;
