// The distogram's bins - out of webgpu/af3/trunk/trunk.js (which re-exports them), so the featuriser's contact
// classes and the CUDA port's exporter take them without the WebGPU trunk behind them.
export const NUM_BINS = 64;
const FIRST_BREAK = 2.3125;
const LAST_BREAK = 21.6875;
const OPENDDE_BINS = 96;
const OPENDDE_FIRST_BREAK = 2.25;
const OPENDDE_LAST_BREAK = 25.75;

/** The distogram bin edges: `bins - 1` of them, evenly spaced (AF3 64-bin [2.3125, 21.6875], OpenDDE 96-bin [2.25, 25.75]). */
export function binEdges(bins = NUM_BINS) {
  const first = bins === OPENDDE_BINS ? OPENDDE_FIRST_BREAK : FIRST_BREAK;
  const last = bins === OPENDDE_BINS ? OPENDDE_LAST_BREAK : LAST_BREAK;
  const breaks = new Float32Array(bins - 1);
  for (let index = 0; index < bins - 1; index += 1) {
    breaks[index] = first + (last - first) * index / (bins - 2);
  }
  return breaks;
}
