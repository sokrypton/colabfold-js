/**
 * The alignment's nearest-centre search, on the GPU.
 *
 * 🔴 IT IS 59% OF PREPARING AN ALIGNMENT AND IT IS SERIAL WITH THE FOLD.
 * `featureStats` at 825 residues, 512 clusters, 1024 extras and two recycles:
 * 640 ms of a 1072 ms featurisation, itself 1.08 s of a 23.9 s fold that the
 * GPU sits out. The next term is a fifth of it. The host loop is already
 * word-parallel - four residues to a 32-bit compare, 6.8x the scalar loop it
 * replaced - and it is still the largest single piece of main-thread work in
 * an AF2 fold.
 *
 * It is a reduction over residues and an argmax over centres, which is a
 * kernel: one workgroup an extra row, the centres split across 64 lanes, then
 * a tree join.
 *
 * 🔴 AND AGREEING EXACTLY IS THE POINT, NOT AGREEING CLOSELY. The assignment
 * decides the cluster profile and so the prediction, so this is held to the
 * host loop's answer element for element, ties included:
 *
 *   - The host keeps the FIRST centre at an equal score. The join packs
 *     `(score << 16) | (0xffff - centre)` into one u32 and takes the MAX, so a
 *     tie is broken towards the lower index by construction rather than by a
 *     comparison somebody has to keep correct. `score` is at most the query's
 *     length and `centre` at most the cluster count, so the pack is exact for
 *     any alignment this repository can hold.
 *   - The padding and the "a code above 20 never agrees" rule come from
 *     `paddedCodeWords` in a3m-features.js, which the host path calls too. A
 *     second copy of that padding is a second chance to get 255-against-254
 *     wrong.
 *   - The zero-byte detect is the exact form, `~(((x & 0x7f7f7f7f) +
 *     0x7f7f7f7f) | x) & 0x80808080`, and NOT the subtraction one - which
 *     marks a zero byte's neighbour as well, so counting the marks overcounts.
 *     See the note on the host loop; it moved 1024 assignments' checksum.
 *
 * 🔴 AND A MULTIMER SEARCH RETURNS EVERY TIED CENTRE, NOT ONLY THE FIRST. AF-Multimer splits a row exactly as
 * near k centres 1/k to each (shared/input/a3m-features.js, nearestCentres), so a search with `tieWords` set
 * keeps each centre's score in workgroup memory and, once the join has found the best, writes a bitmask of
 * the centres that reach it - the host loop's `ties`, word for word. The first-centre answer is written either
 * way, so the monomer's search is the kernel it was.
 *
 * 🔴 EVERY RECYCLE IN ONE SUBMIT. A fold plans all of its recycles before it
 * needs any assignment, so the four searches go up as one dispatch and come
 * back in one map. At 825 residues that is four round trips saved out of four.
 */

const WORKGROUP = 64;
// The most centres a tie-splitting search holds scores for: 4 KiB of workgroup memory, far inside the 16 KiB
// every WebGPU device offers, and twice the 508 clusters AF-Multimer samples.
const MAX_TIE_CENTRES = 1024;
const DEFAULT_MAX_WORKGROUPS = 65535;
const DEFAULT_MAX_STORAGE_BINDING_BYTES = 128 * 1024 * 1024;
const DEFAULT_MAX_BUFFER_BYTES = 256 * 1024 * 1024;

const SHADER = `
struct Parameters {
  rows: u32,
  centres: u32,
  words: u32,
  row_offset: u32,
  centre_offset: u32,
  output_offset: u32,
  tie_words: u32,
  tie_offset: u32,
};
@group(0) @binding(0) var<storage, read> centre_words: array<u32>;
@group(0) @binding(1) var<storage, read> extra_words: array<u32>;
@group(0) @binding(2) var<uniform> p: Parameters;
@group(0) @binding(3) var<storage, read_write> assignments: array<u32>;
@group(0) @binding(4) var<storage, read_write> ties: array<u32>;

var<workgroup> best: array<u32, ${WORKGROUP}>;
var<workgroup> scores: array<u32, ${MAX_TIE_CENTRES}>;

// The count of agreeing bytes in one 32-bit lane of the difference.
fn agreeing(difference: u32) -> u32 {
  let zeros = ~(((difference & 0x7f7f7f7fu) + 0x7f7f7f7fu) | difference) & 0x80808080u;
  return ((zeros >> 7u) & 1u) + ((zeros >> 15u) & 1u)
    + ((zeros >> 23u) & 1u) + ((zeros >> 31u) & 1u);
}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(local_invocation_id) local: vec3<u32>) {
  let row = group.x;
  if (row >= p.rows) { return; }
  let extra_base = p.row_offset + row * p.words;
  // 🔴 THE EMPTY LANE'S CANDIDATE IS ZERO, WHICH LOSES TO EVERY REAL ONE. A
  // real candidate carries 0xffff - centre in its low half, so its packed key
  // is at least 0xffff - centre + 1 > 0 even at a score of zero.
  var mine = 0u;
  for (var centre = local.x; centre < p.centres; centre += ${WORKGROUP}u) {
    let centre_base = p.centre_offset + centre * p.words;
    var score = 0u;
    for (var word = 0u; word < p.words; word += 1u) {
      score += agreeing(centre_words[centre_base + word] ^ extra_words[extra_base + word]);
    }
    let key = (score << 16u) | (0xffffu - centre);
    mine = max(mine, key);
    if (p.tie_words > 0u) { scores[centre] = score; }
  }
  best[local.x] = mine;
  workgroupBarrier();
  if (local.x < 32u) { best[local.x] = max(best[local.x], best[local.x + 32u]); }
  workgroupBarrier();
  if (local.x < 16u) { best[local.x] = max(best[local.x], best[local.x + 16u]); }
  workgroupBarrier();
  if (local.x < 8u) { best[local.x] = max(best[local.x], best[local.x + 8u]); }
  workgroupBarrier();
  if (local.x < 4u) { best[local.x] = max(best[local.x], best[local.x + 4u]); }
  workgroupBarrier();
  if (local.x < 2u) { best[local.x] = max(best[local.x], best[local.x + 2u]); }
  workgroupBarrier();
  if (local.x < 1u) { best[local.x] = max(best[local.x], best[local.x + 1u]); }
  workgroupBarrier();
  if (local.x == 0u) {
    assignments[p.output_offset + row] = 0xffffu - (best[0] & 0xffffu);
  }
  // every centre at the best score, a bit each (the last barrier above published both best[0] and scores)
  let top = best[0] >> 16u;
  for (var word = local.x; word < p.tie_words; word += ${WORKGROUP}u) {
    var bits = 0u;
    for (var bit = 0u; bit < 32u; bit += 1u) {
      let centre = word * 32u + bit;
      if (centre < p.centres && scores[centre] == top) { bits = bits | (1u << bit); }
    }
    ties[p.tie_offset + row * p.tie_words + word] = bits;
  }
}`;


// 🔴 ONE COMPILE PER DEVICE, NOT ONE PER FOLD. The shader is a constant, and a
// pipeline built per call puts a compile on the critical path of every fold -
// the thing this kernel exists to take OFF it.
const PIPELINES = new WeakMap();

async function pipelineFor(device) {
  const existing = PIPELINES.get(device);
  if (existing !== undefined) return existing;
  // 🔴 AN EXPLICIT LAYOUT, BECAUSE THE UNIFORM IS BOUND AT A DYNAMIC OFFSET.
  // `layout: "auto"` never sets hasDynamicOffset, and setBindGroup with an
  // offset against an automatic layout is a validation error rather than a
  // slow path.
  const bindLayout = device.createBindGroupLayout({
    label: "features.nearest-centres.layout",
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE,
        buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 32 } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const pipeline = await device.createComputePipelineAsync({
    label: "features.nearest-centres",
    layout: device.createPipelineLayout({ bindGroupLayouts: [bindLayout] }),
    compute: { module: device.createShaderModule({ code: SHADER }), entryPoint: "main" },
  });

  const built = { pipeline, bindLayout };
  PIPELINES.set(device, built);
  return built;
}

/**
 * One search. `centreWords` and `extraWords` come from `paddedCodeWords`.
 *
 * `splitTies` asks for every tied centre as well (AF-Multimer's clustering).
 *
 * @typedef {{centreWords: Uint32Array, extraWords: Uint32Array,
 *            words: number, rows: number, centres: number, splitTies?: boolean}} Search
 */

const tieWordsOf = (search) => (search.splitTies ? Math.ceil(search.centres / 32) : 0);

/**
 * Partition searches into bounded row-slices and submit chunks so every dispatch
 * stays within `maxComputeWorkgroupsPerDimension`, every storage binding stays
 * within `maxStorageBufferBindingSize`, and every buffer stays within `maxBufferSize`.
 * When all searches fit, this produces one chunk with one slice per search.
 */
function planChunks(searches, limits, stride) {
  const maxWorkgroups = limits?.maxComputeWorkgroupsPerDimension ?? DEFAULT_MAX_WORKGROUPS;
  const maxBufferBytes = limits?.maxBufferSize ?? DEFAULT_MAX_BUFFER_BYTES;
  const maxStorageBytes = Math.min(
    limits?.maxStorageBufferBindingSize ?? DEFAULT_MAX_STORAGE_BINDING_BYTES,
    maxBufferBytes,
  );
  const paramBytes = (count) => (count === 0 ? 0 : (count - 1) * stride + 32);

  const slices = [];
  for (const [searchIndex, search] of searches.entries()) {
    if (search.rows === 0) continue;
    const tieWords = tieWordsOf(search);
    if (search.centreWords.byteLength > maxStorageBytes) {
      throw new RangeError(`nearest-centre search centres require ${search.centreWords.byteLength} bytes, `
        + `past the device's ${maxStorageBytes}-byte storage binding limit`);
    }
    const rowLimits = [
      maxWorkgroups,
      Math.floor(maxStorageBytes / 4),
      Math.floor(maxBufferBytes / ((1 + tieWords) * 4)),
    ];
    if (search.words > 0) rowLimits.push(Math.floor(maxStorageBytes / (search.words * 4)));
    if (tieWords > 0) rowLimits.push(Math.floor(maxStorageBytes / (tieWords * 4)));
    const maxSliceRows = Math.min(...rowLimits);
    if (maxSliceRows < 1 || maxStorageBytes < 4 || maxBufferBytes < 32) {
      throw new RangeError("nearest-centre search cannot fit even one row inside the device's WebGPU limits");
    }
    for (let rowStart = 0; rowStart < search.rows; rowStart += maxSliceRows) {
      const rows = Math.min(maxSliceRows, search.rows - rowStart);
      slices.push({ searchIndex, search, rowStart, rows, tieWords });
    }
  }

  const chunks = [];
  const makeChunk = () => ({
    centreOffsets: new Map(),
    centreUploads: [],
    centreWordsTotal: 0,
    extraWordsTotal: 0,
    outputWordsTotal: 0,
    tieWordsTotal: 0,
    slices: [],
  });

  const tryAdd = (target, slice) => {
    const { searchIndex, search, rows, tieWords } = slice;
    const extraWordsLen = rows * search.words;
    const hasCentres = target.centreOffsets.has(searchIndex);
    const addCentreWords = hasCentres ? 0 : search.centreWords.length;
    const nextCentreBytes = Math.max(4, (target.centreWordsTotal + addCentreWords) * 4);
    const nextExtraBytes = Math.max(4, (target.extraWordsTotal + extraWordsLen) * 4);
    const nextOutputBytes = Math.max(4, (target.outputWordsTotal + rows) * 4);
    const nextTieBytes = Math.max(4, (target.tieWordsTotal + rows * tieWords) * 4);
    const nextReadbackBytes = Math.max(4, (target.outputWordsTotal + rows
      + target.tieWordsTotal + rows * tieWords) * 4);
    const nextParamBytes = paramBytes(target.slices.length + 1);
    if (nextCentreBytes > maxStorageBytes
      || nextExtraBytes > maxStorageBytes
      || nextOutputBytes > maxStorageBytes
      || nextTieBytes > maxStorageBytes
      || nextReadbackBytes > maxBufferBytes
      || nextParamBytes > maxBufferBytes) {
      return false;
    }
    let centreOffset = target.centreOffsets.get(searchIndex);
    if (centreOffset === undefined) {
      centreOffset = target.centreWordsTotal;
      target.centreOffsets.set(searchIndex, centreOffset);
      target.centreUploads.push({ offset: centreOffset, words: search.centreWords });
      target.centreWordsTotal += search.centreWords.length;
    }
    const extraOffset = target.extraWordsTotal;
    const outputOffset = target.outputWordsTotal;
    const tieOffset = target.tieWordsTotal;
    target.extraWordsTotal += extraWordsLen;
    target.outputWordsTotal += rows;
    target.tieWordsTotal += rows * tieWords;
    target.slices.push({
      ...slice,
      centreOffset,
      extraOffset,
      outputOffset,
      tieOffset,
    });
    return true;
  };

  let chunk = null;
  for (const slice of slices) {
    if (chunk === null || !tryAdd(chunk, slice)) {
      chunk = makeChunk();
      if (!tryAdd(chunk, slice)) {
        throw new RangeError("nearest-centre search slice cannot fit inside the device's WebGPU limits");
      }
      chunks.push(chunk);
    }
  }
  return chunks;
}

async function runChunk(device, pipeline, bindLayout, stride, chunk, results) {
  const buffers = [];
  const create = (descriptor) => {
    const buffer = device.createBuffer(descriptor);
    buffers.push(buffer);
    return buffer;
  };
  let scopeOpen = false;
  try {
    device.pushErrorScope("validation");
    scopeOpen = true;

    const centres = create({
      label: "features.centres", size: Math.max(4, chunk.centreWordsTotal * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const extras = create({
      label: "features.extras", size: Math.max(4, chunk.extraWordsTotal * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const output = create({
      label: "features.assignments", size: Math.max(4, chunk.outputWordsTotal * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const tieBuffer = create({
      label: "features.ties", size: Math.max(4, chunk.tieWordsTotal * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    // (one readback for both answers: the assignments, then the tie masks)
    const readback = create({
      label: "features.assignments.read",
      size: Math.max(4, (chunk.outputWordsTotal + chunk.tieWordsTotal) * 4),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const parameters = create({
      label: "features.nearest-centres.parameters",
      size: (chunk.slices.length - 1) * stride + 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    for (const { offset, words } of chunk.centreUploads) {
      if (words.byteLength > 0) {
        device.queue.writeBuffer(centres, offset * 4, words);
      }
    }
    for (const [index, slice] of chunk.slices.entries()) {
      const { search } = slice;
      const extraSlice = slice.rowStart === 0 && slice.rows === search.rows
        && search.extraWords.length === slice.rows * search.words
        ? search.extraWords
        : search.extraWords.subarray(slice.rowStart * search.words,
            (slice.rowStart + slice.rows) * search.words);
      if (extraSlice.byteLength > 0) {
        device.queue.writeBuffer(extras, slice.extraOffset * 4, extraSlice);
      }
      const block = new Uint32Array(8);
      block.set([slice.rows, search.centres, search.words,
        slice.extraOffset, slice.centreOffset, slice.outputOffset,
        slice.tieWords, slice.tieOffset]);
      device.queue.writeBuffer(parameters, stride * index, block);
    }

    const bind = device.createBindGroup({
      layout: bindLayout,
      entries: [
        { binding: 0, resource: { buffer: centres } },
        { binding: 1, resource: { buffer: extras } },
        { binding: 2, resource: { buffer: parameters, size: 32 } },
        { binding: 3, resource: { buffer: output } },
        { binding: 4, resource: { buffer: tieBuffer } },
      ],
    });

    const encoder = device.createCommandEncoder({ label: "features.nearest-centres" });
    const pass = encoder.beginComputePass({ label: "features.nearest-centres" });
    pass.setPipeline(pipeline);
    for (const [index, slice] of chunk.slices.entries()) {
      pass.setBindGroup(0, bind, [stride * index]);
      pass.dispatchWorkgroups(slice.rows);
    }
    pass.end();
    encoder.copyBufferToBuffer(output, 0, readback, 0, Math.max(4, chunk.outputWordsTotal * 4));
    if (chunk.tieWordsTotal > 0) {
      encoder.copyBufferToBuffer(tieBuffer, 0, readback,
        chunk.outputWordsTotal * 4, chunk.tieWordsTotal * 4);
    }
    device.queue.submit([encoder.finish()]);

    scopeOpen = false;
    const error = await device.popErrorScope();
    if (error !== null) {
      throw new Error(`WebGPU nearest-centres validation failed: ${error.message}`);
    }

    await readback.mapAsync(GPUMapMode.READ);
    const all = new Uint32Array(readback.getMappedRange().slice(0));
    readback.unmap();

    for (const slice of chunk.slices) {
      const target = results[slice.searchIndex];
      for (let row = 0; row < slice.rows; row += 1) {
        target.best[slice.rowStart + row] = all[slice.outputOffset + row];
      }
      if (slice.tieWords > 0) {
        const srcStart = chunk.outputWordsTotal + slice.tieOffset;
        const srcEnd = srcStart + slice.rows * slice.tieWords;
        target.ties.set(all.subarray(srcStart, srcEnd), slice.rowStart * slice.tieWords);
      }
    }
  } finally {
    if (scopeOpen) {
      await device.popErrorScope().catch(() => null);
    }
    for (const buffer of buffers) buffer.destroy();
  }
}

/**
 * Run every search (in one submit when it fits device limits, or chunked to stay
 * inside `maxComputeWorkgroupsPerDimension`, `maxStorageBufferBindingSize`, and
 * `maxBufferSize`) and return each search's answer, in the order given, in the
 * host loop's shape: `{best: Uint16Array, ties: Uint32Array | undefined, tieWords: number}`.
 *
 * @param {GPUDevice} device
 * @param {Search[]} searches
 * @returns {Promise<{best: Uint16Array, ties: (Uint32Array|undefined), tieWords: number}[]>}
 */
export async function assignNearestCentres(device, searches) {
  if (searches.length === 0) return [];
  for (const search of searches) {
    if (search.centres > 0xffff) {
      throw new RangeError(`nearest-centre search has ${search.centres} centres, `
        + "past what the tie-breaking pack holds");
    }
    if (search.splitTies && search.centres > MAX_TIE_CENTRES) {
      throw new RangeError(`a tie-splitting nearest-centre search has ${search.centres} centres, `
        + `past the ${MAX_TIE_CENTRES} whose scores it holds`);
    }
    if (search.words * 4 > 0xffff) {
      throw new RangeError(`nearest-centre search has rows of ${search.words * 4} bytes, `
        + "past what the tie-breaking pack holds");
    }
  }

  const results = searches.map((search) => {
    const tieWords = tieWordsOf(search);
    return {
      best: new Uint16Array(search.rows),
      ties: tieWords === 0 ? undefined : new Uint32Array(search.rows * tieWords),
      tieWords,
    };
  });

  // 🔴 ONE UNIFORM BUFFER, BOUND AT A DYNAMIC OFFSET PER DISPATCH, so a set of
  // recycles that fits in device limits is still one submit. The offset has to
  // be a multiple of the device's alignment, which is 256 on every adapter measured.
  const stride = Math.max(32,
    device.limits?.minUniformBufferOffsetAlignment ?? 256);
  const chunks = planChunks(searches, device.limits, stride);
  if (chunks.length === 0) return results;

  const { pipeline, bindLayout } = await pipelineFor(device);
  for (const chunk of chunks) {
    await runChunk(device, pipeline, bindLayout, stride, chunk, results);
  }
  return results;
}
