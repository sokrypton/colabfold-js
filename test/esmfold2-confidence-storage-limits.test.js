/**
 * WebGPU buffer, storage-binding, offset-alignment, binding-count, and workgroup-dispatch
 * limit enforcement for `webgpu/esmfold2/confidence.js`.
 *
 * At 725+ tokens, `paeOut` (`pairs * 64 * 4` bytes) crosses WebGPU's 128 MiB
 * `maxStorageBufferBindingSize` floor (and past 1024 tokens crosses the 256 MiB
 * `maxBufferSize` floor); larger pairs also require >5 segments where binding all
 * segments simultaneously exceeds `maxStorageBuffersPerShaderStage = 8`.
 */
import assert from "node:assert/strict";
import test from "node:test";

import { layerNorm, linear } from "../cpu/af3/trunk/pairformer.js";
import { categoricalMean, singleFromPair } from "../cpu/esmfold2/confidence.js";
import {
  esmfold2ConfidenceFold,
  esmfold2ConfidencePairInit,
  esmfold2ConfidenceReadouts,
} from "../webgpu/esmfold2/confidence.js";
import { Esmfold2TrunkGpu } from "../webgpu/esmfold2/trunk.js";
import { HostSpill } from "../webgpu/runtime/host-spill.js";
import { GpuBufferAllocator } from "../webgpu/runtime/allocator.js";
import { setDeviceTuning } from "../webgpu/runtime/device-profile.js";
import { allocatePairSized, segmentRowsFor } from "../webgpu/runtime/segmented.js";

globalThis.GPUBufferUsage ??= {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
};

globalThis.GPUMapMode ??= { READ: 0x0001, WRITE: 0x0002 };

/** Deterministic pseudo-random Float32Array in [-0.5, 0.5]. */
function seeded(length, seed) {
  const out = new Float32Array(length);
  let state = seed >>> 0;
  for (let i = 0; i < length; i += 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    out[i] = ((state >>> 8) / 0x01000000) - 0.5;
  }
  return out;
}

function u32Const(code, name) {
  const match = new RegExp(`const\\s+${name}:\\s*u32\\s*=\\s*(\\d+)u;`).exec(code);
  return match === null ? undefined : Number(match[1]);
}

function classifyShader(code) {
  const gridWidth = u32Const(code, "GRID_WIDTH") ?? 32_768;
  const hasUniformChunk = /@binding\(\d+\)\s+var<uniform>\s+chunk:/.test(code);
  if (code.includes("EDGES_AT") && code.includes("COORDS_AT")) {
    return {
      kind: "pairInit",
      tokens: u32Const(code, "TOKENS"),
      channels: u32Const(code, "CHANNELS"),
      edges: u32Const(code, "EDGES"),
      scaleAt: u32Const(code, "SCALE_AT"),
      offsetAt: u32Const(code, "OFFSET_AT"),
      edgesAt: u32Const(code, "EDGES_AT"),
      coordsAt: u32Const(code, "COORDS_AT"),
      gridWidth,
      hasUniformChunk,
    };
  }
  if (code.includes("left[iBase") && code.includes("right[jBase")) {
    return {
      kind: "rankOneProject",
      tokens: u32Const(code, "TOKENS"),
      channels: u32Const(code, "CHANNELS"),
      outChannels: u32Const(code, "OUT"),
      gridWidth,
      hasUniformChunk,
    };
  }
  if (code.includes("fn biased(")) {
    const segMatch = /switch\s*\(element\s*>>\s*(\d+)u\)/.exec(code);
    return {
      kind: "pool",
      tokens: u32Const(code, "TOKENS"),
      channels: u32Const(code, "CHANNELS"),
      gridWidth,
      hasUniformChunk,
      segmentedShift: segMatch === null ? undefined : Number(segMatch[1]),
    };
  }
  if (code.includes("const IN: u32") && code.includes("const OUT: u32")) {
    const segMatch = /switch\s*\(element\s*>>\s*(\d+)u\)/.exec(code);
    return {
      kind: "projectRows",
      rows: u32Const(code, "ROWS"),
      inChannels: u32Const(code, "IN"),
      outChannels: u32Const(code, "OUT"),
      gridWidth,
      hasUniformChunk,
      segmentedShift: segMatch === null ? undefined : Number(segMatch[1]),
    };
  }
  if (code.includes("const BINS: u32") && code.includes("table[atom]")) {
    return {
      kind: "plddtLogits",
      channels: u32Const(code, "CHANNELS"),
      bins: u32Const(code, "BINS"),
      gridWidth,
      hasUniformChunk,
    };
  }
  if (code.includes("accumulator[index] = accumulator[index] + delta[index]")) {
    return {
      kind: "add",
      gridWidth,
    };
  }
  throw new Error(`unrecognised WGSL shader in mock device:\n${code.slice(0, 200)}`);
}

function bindingMeta(code) {
  const bindings = new Map();
  const re = /@group\(0\)\s+@binding\((\d+)\)\s+var<(storage|uniform)(?:,\s*(read|read_write))?>/g;
  for (const match of code.matchAll(re)) {
    bindings.set(Number(match[1]), { kind: match[2], access: match[3] ?? "read" });
  }
  return bindings;
}

function sliceFloat32(entry) {
  const offset = entry.offset ?? 0;
  const size = entry.size ?? (entry.buffer.size - offset);
  return new Float32Array(entry.buffer._data, offset, size / 4);
}

function sliceUint32(entry) {
  const offset = entry.offset ?? 0;
  const size = entry.size ?? (entry.buffer.size - offset);
  return new Uint32Array(entry.buffer._data, offset, size / 4);
}

function executeKernel(shader, bindGroup, gx, gy) {
  const at = (binding) => bindGroup.entries.get(binding);
  const f = Math.fround;

  if (shader.kind === "projectRows") {
    const { inChannels, outChannels, gridWidth, hasUniformChunk, segmentedShift } = shader;
    const weight = sliceFloat32(at(1));
    const out = sliceFloat32(at(2));
    let rows = shader.rows;
    let lead = 0;
    let outOffset = 0;
    if (hasUniformChunk) {
      const chunk = sliceUint32(at(3));
      rows = chunk[0];
      lead = chunk[1];
      outOffset = chunk[2];
    }
    const maxSlots = gx * gy * 64;
    assert.ok(maxSlots >= rows * outChannels,
      `projectRows dispatch ${gx}x${gy} (${maxSlots} lanes) does not cover ${rows * outChannels} slots`);

    let readSource;
    if (segmentedShift !== undefined) {
      const segs = [sliceFloat32(at(0))];
      for (let b = 3; at(b) !== undefined; b += 1) segs.push(sliceFloat32(at(b)));
      const mask = (1 << segmentedShift) - 1;
      readSource = (element) => segs[Math.min(element >>> segmentedShift, segs.length - 1)][element & mask];
    } else {
      const src = sliceFloat32(at(0));
      readSource = (element) => src[element];
    }

    for (let row = 0; row < rows; row += 1) {
      const rBase = lead + row * inChannels;
      for (let o = 0; o < outChannels; o += 1) {
        let sum = 0;
        for (let c = 0; c < inChannels; c += 1) {
          sum = f(sum + f(readSource(rBase + c) * weight[c * outChannels + o]));
        }
        out[outOffset + row * outChannels + o] = sum;
      }
    }
    return;
  }

  if (shader.kind === "pool") {
    const { tokens, channels, hasUniformChunk, segmentedShift } = shader;
    const scores = sliceFloat32(at(1));
    const mask = sliceFloat32(at(2));
    const out = sliceFloat32(at(3));
    let iCount = tokens;
    let lead = 0;
    let split = 0xffffffff;
    let outRowOffset = 0;
    let readPair;
    if (hasUniformChunk) {
      const pair0 = sliceFloat32(at(0));
      const pair1 = sliceFloat32(at(4));
      const chunk = sliceUint32(at(5));
      iCount = chunk[0];
      lead = chunk[1];
      split = chunk[2];
      outRowOffset = chunk[3];
      readPair = (element) => (element < split ? pair0[lead + element] : pair1[element - split]);
    } else if (segmentedShift !== undefined) {
      const segs = [sliceFloat32(at(0))];
      for (let b = 4; at(b) !== undefined; b += 1) segs.push(sliceFloat32(at(b)));
      const maskBits = (1 << segmentedShift) - 1;
      readPair = (element) => segs[Math.min(element >>> segmentedShift, segs.length - 1)][element & maskBits];
    } else {
      const pair = sliceFloat32(at(0));
      readPair = (element) => pair[element];
    }
    assert.ok(gx * gy >= iCount, `pool dispatch ${gx}x${gy} does not cover ${iCount} rows`);

    for (let i = 0; i < iCount; i += 1) {
      let peak = -3.4e38;
      for (let j = 0; j < tokens; j += 1) {
        const v = mask[j] > 0.5 ? scores[i * tokens + j] : -1e9;
        if (v > peak) peak = v;
      }
      const weights = new Float32Array(tokens);
      let denom = 0;
      for (let j = 0; j < tokens; j += 1) {
        const v = mask[j] > 0.5 ? scores[i * tokens + j] : -1e9;
        const w = f(Math.exp(f(v - peak)));
        weights[j] = w;
        denom = f(denom + w);
      }
      const pairRow = i * tokens * channels;
      for (let c = 0; c < channels; c += 1) {
        let sum = 0;
        for (let j = 0; j < tokens; j += 1) {
          sum = f(sum + f(weights[j] * readPair(pairRow + j * channels + c)));
        }
        out[(outRowOffset + i) * channels + c] = f(sum / denom);
      }
    }
    return;
  }

  if (shader.kind === "rankOneProject") {
    const { tokens, channels, outChannels } = shader;
    const left = sliceFloat32(at(0));
    const right = sliceFloat32(at(1));
    const weight = sliceFloat32(at(2));
    const out = sliceFloat32(at(3));
    const chunk = sliceUint32(at(4));
    const firstRow = chunk[0];
    const rows = chunk[1];
    assert.ok(gx * gy * 64 >= rows * outChannels,
      `rankOneProject dispatch ${gx}x${gy} does not cover ${rows * outChannels} slots`);
    for (let r = 0; r < rows; r += 1) {
      const row = firstRow + r;
      const i = Math.floor(row / tokens);
      const j = row % tokens;
      for (let o = 0; o < outChannels; o += 1) {
        let sum = 0;
        for (let c = 0; c < channels; c += 1) {
          const prod = f(left[i * channels + c] * right[j * channels + c]);
          sum = f(sum + f(prod * weight[c * outChannels + o]));
        }
        out[r * outChannels + o] = sum;
      }
    }
    return;
  }

  if (shader.kind === "pairInit") {
    const { tokens, channels, edges, scaleAt, offsetAt, edgesAt, coordsAt } = shader;
    const pair = sliceFloat32(at(0));
    const constants = sliceFloat32(at(1));
    const rowsBuf = sliceFloat32(at(2));
    const colsBuf = sliceFloat32(at(3));
    const extra = sliceFloat32(at(4));
    const embedding = sliceFloat32(at(5));
    const out = sliceFloat32(at(6));
    const pairbias = sliceFloat32(at(7));
    const chunk = sliceUint32(at(8));
    const firstRow = chunk[0];
    const rows = chunk[1];
    assert.ok(gx * gy >= rows, `pairInit dispatch ${gx}x${gy} does not cover ${rows} rows`);
    for (let chunkRow = 0; chunkRow < rows; chunkRow += 1) {
      const row = firstRow + chunkRow;
      const i = Math.floor(row / tokens);
      const j = row % tokens;
      const rowBase = chunkRow * channels;
      let mean = 0;
      for (let c = 0; c < channels; c += 1) mean = f(mean + pair[rowBase + c]);
      mean = f(mean / channels);
      let squares = 0;
      for (let c = 0; c < channels; c += 1) {
        const d = f(pair[rowBase + c] - mean);
        squares = f(squares + f(d * d));
      }
      const inverse = f(1 / Math.sqrt(f(f(squares / channels) + 1e-5)));
      let squared = 0;
      for (let axis = 0; axis < 3; axis += 1) {
        const delta = f(constants[coordsAt + i * 3 + axis] - constants[coordsAt + j * 3 + axis]);
        squared = f(squared + f(delta * delta));
      }
      const length = f(Math.sqrt(squared));
      let bucket = 0;
      for (let edge = 0; edge < edges; edge += 1) {
        if (length > constants[edgesAt + edge]) bucket += 1;
      }
      const iBase = i * channels;
      const jBase = j * channels;
      const bBase = bucket * channels;
      for (let c = 0; c < channels; c += 1) {
        const normed = f(f(f(pair[rowBase + c] - mean) * inverse) * constants[scaleAt + c]
          + constants[offsetAt + c]);
        out[rowBase + c] = f(f(f(f(f(normed + pairbias[rowBase + c]) + rowsBuf[iBase + c])
          + colsBuf[jBase + c]) + extra[rowBase + c]) + embedding[bBase + c]);
      }
    }
    return;
  }

  if (shader.kind === "plddtLogits") {
    const { channels, bins } = shader;
    const source = sliceFloat32(at(0));
    const weight = sliceFloat32(at(1));
    const table = sliceUint32(at(2));
    const out = sliceFloat32(at(3));
    const chunk = sliceUint32(at(4));
    const atoms = chunk[0];
    assert.ok(gx * gy * 64 >= atoms * bins,
      `plddtLogits dispatch ${gx}x${gy} does not cover ${atoms * bins} slots`);
    for (let atom = 0; atom < atoms; atom += 1) {
      const aBase = atom * channels;
      for (let bin = 0; bin < bins; bin += 1) {
        const base = table[atom] * channels * bins + bin;
        let sum = 0;
        for (let c = 0; c < channels; c += 1) {
          sum = f(sum + f(source[aBase + c] * weight[base + c * bins]));
        }
        out[atom * bins + bin] = sum;
      }
    }
    return;
  }

  if (shader.kind === "add") {
    const acc = sliceFloat32(at(0));
    const delta = sliceFloat32(at(1));
    const len = Math.min(acc.length, delta.length);
    assert.ok(gx * gy * 64 >= len, `add dispatch ${gx}x${gy} does not cover ${len} elements`);
    for (let i = 0; i < len; i += 1) acc[i] = f(acc[i] + delta[i]);
    return;
  }

  throw new Error(`unhandled shader kind ${shader.kind}`);
}

/**
 * Realistic mock WebGPU device enforcing `maxBufferSize`, `maxStorageBufferBindingSize`,
 * `minStorageBufferOffsetAlignment`, `maxStorageBuffersPerShaderStage`, and
 * `maxComputeWorkgroupsPerDimension`, and executing compute passes against buffer bytes.
 */
function createLimitCheckingDevice(customLimits = {}) {
  const limits = {
    maxBufferSize: 256 * 1024 * 1024,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    minStorageBufferOffsetAlignment: 256,
    maxStorageBuffersPerShaderStage: 8,
    maxComputeWorkgroupsPerDimension: 65_535,
    ...customLimits,
  };
  const stats = {
    maxBufferAllocated: 0,
    maxStorageBindingSize: 0,
    maxStorageBindingsPerBindGroup: 0,
    maxWorkgroupX: 0,
    maxWorkgroupY: 0,
    maxWorkgroupZ: 0,
    dispatches: 0,
    submits: 0,
    openErrorScopes: 0,
    violations: [],
  };

  const errorScopes = [];
  const recordValidation = (message) => {
    stats.violations.push(message);
    if (errorScopes.length > 0) {
      const top = errorScopes[errorScopes.length - 1];
      if (top.error === null) top.error = { message };
    }
  };

  const device = {
    limits,
    stats,
    pushErrorScope(filter) {
      errorScopes.push({ filter, error: null });
      stats.openErrorScopes = errorScopes.length;
    },
    async popErrorScope() {
      const scope = errorScopes.pop();
      stats.openErrorScopes = errorScopes.length;
      return scope === undefined ? null : scope.error;
    },
    createShaderModule({ code }) {
      return { code, shader: classifyShader(code), bindings: bindingMeta(code) };
    },
    async createComputePipelineAsync({ compute }) {
      const { module } = compute;
      const layout = { bindings: module.bindings, shader: module.shader };
      return {
        module,
        getBindGroupLayout(index) {
          assert.equal(index, 0);
          return layout;
        },
      };
    },
    createBuffer({ label = "", size, usage }) {
      if (size > limits.maxBufferSize) {
        recordValidation(
          `buffer "${label}" size ${size} exceeds maxBufferSize (${limits.maxBufferSize})`);
      }
      stats.maxBufferAllocated = Math.max(stats.maxBufferAllocated, size);
      const data = new ArrayBuffer(size);
      let mapped = false;
      let destroyed = false;
      return {
        label,
        size,
        usage,
        _data: data,
        get _destroyed() { return destroyed; },
        async mapAsync(mode, offset = 0, byteLength = size - offset) {
          if ((usage & GPUBufferUsage.MAP_READ) === 0 || (mode & GPUMapMode.READ) === 0) {
            throw new Error(`buffer "${label}" is not MAP_READ`);
          }
          if (offset < 0 || byteLength < 0 || offset + byteLength > size) {
            throw new RangeError(`mapAsync(${offset}, ${byteLength}) out of bounds for ${size}`);
          }
          mapped = true;
        },
        getMappedRange(offset = 0, byteLength = size - offset) {
          if (!mapped) throw new Error(`buffer "${label}" is not mapped`);
          return data.slice(offset, offset + byteLength);
        },
        unmap() {
          mapped = false;
        },
        destroy() {
          destroyed = true;
        },
      };
    },
    createBindGroup({ layout, entries }) {
      const map = new Map();
      let storageCount = 0;
      for (const entry of entries) {
        const meta = layout.bindings.get(entry.binding);
        if (meta === undefined) {
          recordValidation(`unexpected binding ${entry.binding}`);
          continue;
        }
        const { buffer, offset = 0 } = entry.resource;
        const size = entry.resource.size ?? (buffer.size - offset);
        if (offset < 0 || size <= 0 || offset + size > buffer.size) {
          recordValidation(
            `binding ${entry.binding} (${buffer.label}) range [${offset}, ${offset + size}) `
            + `out of bounds for buffer size ${buffer.size}`);
        }
        if (meta.kind === "storage") {
          storageCount += 1;
          if ((buffer.usage & GPUBufferUsage.STORAGE) === 0) {
            recordValidation(`binding ${entry.binding} (${buffer.label}) lacks STORAGE usage`);
          }
          if (offset % limits.minStorageBufferOffsetAlignment !== 0) {
            recordValidation(
              `binding ${entry.binding} (${buffer.label}) offset ${offset} is not aligned to `
              + `minStorageBufferOffsetAlignment (${limits.minStorageBufferOffsetAlignment})`);
          }
          if (size > limits.maxStorageBufferBindingSize) {
            recordValidation(
              `binding ${entry.binding} (${buffer.label}) size ${size} exceeds `
              + `maxStorageBufferBindingSize (${limits.maxStorageBufferBindingSize})`);
          }
          stats.maxStorageBindingSize = Math.max(stats.maxStorageBindingSize, size);
        } else if (meta.kind === "uniform") {
          if ((buffer.usage & GPUBufferUsage.UNIFORM) === 0) {
            recordValidation(`binding ${entry.binding} (${buffer.label}) lacks UNIFORM usage`);
          }
        }
        map.set(entry.binding, { buffer, offset, size });
      }
      stats.maxStorageBindingsPerBindGroup = Math.max(
        stats.maxStorageBindingsPerBindGroup, storageCount);
      if (storageCount > limits.maxStorageBuffersPerShaderStage) {
        recordValidation(
          `bind group binds ${storageCount} storage buffers, exceeding `
          + `maxStorageBuffersPerShaderStage (${limits.maxStorageBuffersPerShaderStage})`);
      }
      return { layout, entries: map };
    },
    createCommandEncoder() {
      const commands = [];
      return {
        beginComputePass() {
          let pipeline = null;
          let bindGroup = null;
          return {
            setPipeline(p) { pipeline = p; },
            setBindGroup(index, bg) {
              assert.equal(index, 0);
              bindGroup = bg;
            },
            dispatchWorkgroups(x, y = 1, z = 1) {
              stats.dispatches += 1;
              stats.maxWorkgroupX = Math.max(stats.maxWorkgroupX, x);
              stats.maxWorkgroupY = Math.max(stats.maxWorkgroupY, y);
              stats.maxWorkgroupZ = Math.max(stats.maxWorkgroupZ, z);
              if (x > limits.maxComputeWorkgroupsPerDimension
                  || y > limits.maxComputeWorkgroupsPerDimension
                  || z > limits.maxComputeWorkgroupsPerDimension) {
                recordValidation(
                  `dispatchWorkgroups(${x}, ${y}, ${z}) exceeds `
                  + `maxComputeWorkgroupsPerDimension (${limits.maxComputeWorkgroupsPerDimension})`);
              }
              commands.push({ type: "dispatch", pipeline, bindGroup, x, y, z });
            },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, byteLength) {
          if ((src.usage & GPUBufferUsage.COPY_SRC) === 0) {
            recordValidation(`copy src "${src.label}" lacks COPY_SRC`);
          }
          if ((dst.usage & GPUBufferUsage.COPY_DST) === 0) {
            recordValidation(`copy dst "${dst.label}" lacks COPY_DST`);
          }
          if (srcOffset < 0 || srcOffset + byteLength > src.size) {
            recordValidation(`copy src "${src.label}" [${srcOffset}, ${srcOffset + byteLength}) out of bounds (${src.size})`);
          }
          if (dstOffset < 0 || dstOffset + byteLength > dst.size) {
            recordValidation(`copy dst "${dst.label}" [${dstOffset}, ${dstOffset + byteLength}) out of bounds (${dst.size})`);
          }
          commands.push({ type: "copy", src, srcOffset, dst, dstOffset, byteLength });
        },
        finish() { return { commands }; },
      };
    },
    queue: {
      writeBuffer(buffer, bufferOffset, data, dataOffset = 0, size) {
        if ((buffer.usage & GPUBufferUsage.COPY_DST) === 0) {
          recordValidation(`writeBuffer target "${buffer.label}" lacks COPY_DST`);
        }
        let srcBytes;
        if (data instanceof ArrayBuffer) {
          const byteLen = size ?? (data.byteLength - dataOffset);
          srcBytes = new Uint8Array(data, dataOffset, byteLen);
        } else if (ArrayBuffer.isView(data)) {
          const elemBytes = data.BYTES_PER_ELEMENT ?? 1;
          const byteOffset = data.byteOffset + dataOffset * elemBytes;
          const byteLen = size === undefined ? (data.byteLength - dataOffset * elemBytes) : size * elemBytes;
          srcBytes = new Uint8Array(data.buffer, byteOffset, byteLen);
        } else {
          throw new TypeError("unsupported writeBuffer data");
        }
        if (bufferOffset < 0 || bufferOffset + srcBytes.byteLength > buffer.size) {
          recordValidation(
            `writeBuffer on "${buffer.label}" [${bufferOffset}, ${bufferOffset + srcBytes.byteLength}) `
            + `out of bounds (${buffer.size})`);
          return;
        }
        new Uint8Array(buffer._data, bufferOffset, srcBytes.byteLength).set(srcBytes);
      },
      submit(commandBuffers) {
        stats.submits += 1;
        if (stats.violations.length > 0) return;
        for (const cb of commandBuffers) {
          for (const cmd of cb.commands) {
            if (cmd.type === "dispatch") {
              executeKernel(cmd.pipeline.module.shader, cmd.bindGroup, cmd.x, cmd.y);
            } else if (cmd.type === "copy") {
              new Uint8Array(cmd.dst._data, cmd.dstOffset, cmd.byteLength)
                .set(new Uint8Array(cmd.src._data, cmd.srcOffset, cmd.byteLength));
            }
          }
        }
      },
      async onSubmittedWorkDone() {},
    },
  };
  setDeviceTuning(device, { runtimeLoopBounds: false });
  return device;
}

function makeReadoutFixture({ tokens, channels, single, paeBins, seed = 17 }) {
  const pairs = tokens * tokens;
  const pair = seeded(pairs * channels, seed);
  const tokenMask = new Float32Array(tokens).fill(1);
  if (tokens >= 4) tokenMask[tokens - 1] = 0; // exercise masked column (-1e9 bias)
  const weights = {
    pairChannels: channels,
    singleChannels: single,
    paeBins,
    poolingAttention: seeded(channels, seed + 1),
    poolingOutput: seeded(channels * single, seed + 2),
    pae: seeded(channels * paeBins, seed + 3),
  };
  return { tokens, pair, tokenMask, weights };
}

function assertClose(got, want, tol, label) {
  assert.equal(got.length, want.length, `${label}: length mismatch`);
  let maxDiff = 0;
  for (let i = 0; i < got.length; i += 1) {
    const diff = Math.abs(got[i] - want[i]);
    if (diff > maxDiff) maxDiff = diff;
  }
  assert.ok(maxDiff <= tol, `${label}: max abs diff ${maxDiff} exceeds ${tol}`);
}

test("esmfold2ConfidenceReadouts chunks paeOut under maxStorageBufferBindingSize=4096 with exact parity", async () => {
  // tokens=8, paeBins=64 => paeOut is 64 * 64 * 4 = 16,384 bytes (4x over the 4096-byte binding ceiling).
  const fixture = makeReadoutFixture({ tokens: 8, channels: 16, single: 16, paeBins: 64, seed: 101 });

  const unconstrained = createLimitCheckingDevice();
  const baseline = await esmfold2ConfidenceReadouts(
    unconstrained,
    { tokens: fixture.tokens, pair: fixture.pair, tokenMask: fixture.tokenMask },
    fixture.weights,
  );

  // Test when maxBufferSize allows the full allocation (like WebGPU's 256 MiB floor)
  // while maxStorageBufferBindingSize is tighter (like WebGPU's 128 MiB floor).
  const bindingOnly = createLimitCheckingDevice({
    maxStorageBufferBindingSize: 4096,
    maxBufferSize: 256 * 1024 * 1024,
    minStorageBufferOffsetAlignment: 256,
    maxStorageBuffersPerShaderStage: 8,
    maxComputeWorkgroupsPerDimension: 65_535,
  });
  const gotBindingOnly = await esmfold2ConfidenceReadouts(
    bindingOnly,
    { tokens: fixture.tokens, pair: fixture.pair, tokenMask: fixture.tokenMask },
    fixture.weights,
  );
  assert.deepEqual(bindingOnly.stats.violations, []);
  assert.ok(bindingOnly.stats.maxStorageBindingSize <= 4096);
  assert.deepEqual(gotBindingOnly.single, baseline.single);
  assert.deepEqual(gotBindingOnly.paeLogits, baseline.paeLogits);

  const constrained = createLimitCheckingDevice({
    maxStorageBufferBindingSize: 4096,
    maxBufferSize: 4096,
    minStorageBufferOffsetAlignment: 256,
    maxStorageBuffersPerShaderStage: 8,
    maxComputeWorkgroupsPerDimension: 65_535,
  });
  const got = await esmfold2ConfidenceReadouts(
    constrained,
    { tokens: fixture.tokens, pair: fixture.pair, tokenMask: fixture.tokenMask },
    fixture.weights,
  );

  assert.deepEqual(constrained.stats.violations, []);
  assert.ok(constrained.stats.maxBufferAllocated <= 4096);
  assert.ok(constrained.stats.maxStorageBindingSize <= 4096);
  assert.ok(constrained.stats.maxStorageBindingsPerBindGroup <= 8);

  // Bit-exact against single-shot unconstrained GPU execution.
  assert.deepEqual(got.single, baseline.single);
  assert.deepEqual(got.paeLogits, baseline.paeLogits);

  // Numerical parity against independent CPU reference (f32 vs f64 accumulation).
  const cpuSingle = singleFromPair(
    fixture.pair, fixture.tokenMask, fixture.tokens,
    fixture.weights.pairChannels, fixture.weights.singleChannels, fixture.weights,
  );
  const cpuPae = linear(
    fixture.pair, fixture.tokens * fixture.tokens,
    fixture.weights.pairChannels, fixture.weights.paeBins, fixture.weights.pae,
  );
  assertClose(got.single, cpuSingle, 1e-5, "single vs CPU reference");
  assertClose(got.paeLogits, cpuPae, 1e-5, "paeLogits vs CPU reference");
});

test("esmfold2ConfidenceReadouts handles segmented pair with straddling token rows and >8 segments", async () => {
  // tokens=10, channels=16 => pair is 100 * 16 * 4 = 6400 bytes > 4096 (segmentRows=64);
  // token row 6 (pair rows 60..69) straddles the segment boundary at row 64, and token row 7
  // starts at byte offset 384 inside segment 1 (not aligned to 256).
  const straddle = makeReadoutFixture({ tokens: 10, channels: 16, single: 16, paeBins: 64, seed: 202 });
  const baseline = await esmfold2ConfidenceReadouts(
    createLimitCheckingDevice(),
    { tokens: straddle.tokens, pair: straddle.pair, tokenMask: straddle.tokenMask },
    straddle.weights,
  );

  const tight = createLimitCheckingDevice({
    maxStorageBufferBindingSize: 4096,
    maxBufferSize: 4096,
    minStorageBufferOffsetAlignment: 256,
    maxStorageBuffersPerShaderStage: 8,
  });
  const gotHost = await esmfold2ConfidenceReadouts(
    tight,
    { tokens: straddle.tokens, pair: straddle.pair, tokenMask: straddle.tokenMask },
    straddle.weights,
  );
  assert.deepEqual(tight.stats.violations, []);
  assert.ok(tight.stats.maxBufferAllocated <= 4096);
  assert.ok(tight.stats.maxStorageBindingSize <= 4096);
  assert.deepEqual(gotHost.single, baseline.single);
  assert.deepEqual(gotHost.paeLogits, baseline.paeLogits);

  // Unsegmented pairBuffer larger than maxStorageBufferBindingSize (valid when maxBufferSize > maxBinding).
  const splitLimits = createLimitCheckingDevice({
    maxStorageBufferBindingSize: 4096,
    maxBufferSize: 65_536,
    minStorageBufferOffsetAlignment: 256,
    maxStorageBuffersPerShaderStage: 8,
  });
  const allocator = new GpuBufferAllocator(splitLimits);
  const wholePair = allocator.upload("test.whole-pair", straddle.pair, GPUBufferUsage.STORAGE);
  try {
    const gotBuffer = await esmfold2ConfidenceReadouts(
      splitLimits,
      { tokens: straddle.tokens, pairBuffer: wholePair.buffer, tokenMask: straddle.tokenMask },
      straddle.weights,
      { allocator },
    );
    assert.deepEqual(splitLimits.stats.violations, []);
    assert.ok(splitLimits.stats.maxStorageBindingSize <= 4096);
    assert.deepEqual(gotBuffer.single, baseline.single);
    assert.deepEqual(gotBuffer.paeLogits, baseline.paeLogits);
  } finally {
    wholePair.release();
  }

  // >5 segments on pairAllocation (9 segments): binding all segments simultaneously would exceed 8 storage buffers.
  const manySeg = makeReadoutFixture({ tokens: 24, channels: 8, single: 16, paeBins: 64, seed: 303 });
  const manyBaseline = await esmfold2ConfidenceReadouts(
    createLimitCheckingDevice(),
    { tokens: manySeg.tokens, pair: manySeg.pair, tokenMask: manySeg.tokenMask },
    manySeg.weights,
  );
  const tiny = createLimitCheckingDevice({
    maxStorageBufferBindingSize: 2048,
    maxBufferSize: 2048,
    minStorageBufferOffsetAlignment: 256,
    maxStorageBuffersPerShaderStage: 8,
  });
  const tinyAlloc = new GpuBufferAllocator(tiny);
  const pairs = manySeg.tokens * manySeg.tokens;
  const rowBytes = manySeg.weights.pairChannels * 4;
  const segRows = segmentRowsFor(tiny, pairs, rowBytes);
  const segPair = allocatePairSized(
    tinyAlloc, "test.seg-pair", pairs, rowBytes,
    GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, segRows,
  );
  assert.equal(segPair.segments.length, 9);
  for (let s = 0; s < segPair.segments.length; s += 1) {
    const first = s * segRows;
    const count = Math.min(segRows, pairs - first);
    tiny.queue.writeBuffer(
      segPair.segments[s].buffer, 0,
      manySeg.pair.buffer, manySeg.pair.byteOffset + first * rowBytes, count * rowBytes,
    );
  }
  try {
    const gotSeg = await esmfold2ConfidenceReadouts(
      tiny,
      { tokens: manySeg.tokens, pairAllocation: segPair, tokenMask: manySeg.tokenMask },
      manySeg.weights,
      { allocator: tinyAlloc },
    );
    assert.deepEqual(tiny.stats.violations, []);
    assert.ok(tiny.stats.maxBufferAllocated <= 2048);
    assert.ok(tiny.stats.maxStorageBindingSize <= 2048);
    assert.ok(tiny.stats.maxStorageBindingsPerBindGroup <= 8);
    assert.deepEqual(gotSeg.single, manyBaseline.single);
    assert.deepEqual(gotSeg.paeLogits, manyBaseline.paeLogits);
  } finally {
    segPair.release();
  }
});

test("esmfold2ConfidenceReadouts respects maxComputeWorkgroupsPerDimension", async () => {
  // tokens=8, paeBins=64 => 64 workgroups unchunked, exceeding limit=8.
  const fixture = makeReadoutFixture({ tokens: 8, channels: 16, single: 16, paeBins: 64, seed: 404 });
  const baseline = await esmfold2ConfidenceReadouts(
    createLimitCheckingDevice(),
    { tokens: fixture.tokens, pair: fixture.pair, tokenMask: fixture.tokenMask },
    fixture.weights,
  );
  const wgLimited = createLimitCheckingDevice({
    maxStorageBufferBindingSize: 65_536,
    maxBufferSize: 65_536,
    maxComputeWorkgroupsPerDimension: 8,
  });
  const got = await esmfold2ConfidenceReadouts(
    wgLimited,
    { tokens: fixture.tokens, pair: fixture.pair, tokenMask: fixture.tokenMask },
    fixture.weights,
  );
  assert.deepEqual(wgLimited.stats.violations, []);
  assert.ok(wgLimited.stats.maxWorkgroupX <= 8);
  assert.ok(wgLimited.stats.maxWorkgroupY <= 8);
  assert.deepEqual(got.single, baseline.single);
  assert.deepEqual(got.paeLogits, baseline.paeLogits);
});

test("esmfold2ConfidencePairInit respects storage, buffer, and workgroup limits", async () => {
  const tokens = 10;
  const channels = 16;
  const edges = 15;
  const pairs = tokens * tokens;
  const input = {
    tokens,
    pair: seeded(pairs * channels, 501),
    rows: seeded(tokens * channels, 502),
    cols: seeded(tokens * channels, 503),
    left: seeded(tokens * channels, 504),
    right: seeded(tokens * channels, 505),
    repCoordinates: seeded(tokens * 3, 506),
    pairBias: seeded(pairs * channels, 507),
  };
  const weights = {
    pairChannels: channels,
    zNormScale: seeded(channels, 508),
    zNormOffset: seeded(channels, 509),
    boundaries: Float32Array.from({ length: edges }, (_, i) => 0.05 * (i + 1)),
    distanceEmbedding: seeded((edges + 1) * channels, 510),
    sToZProdOut: seeded(channels * channels, 511),
  };

  const baseline = await esmfold2ConfidencePairInit(createLimitCheckingDevice(), input, weights);

  const constrained = createLimitCheckingDevice({
    maxStorageBufferBindingSize: 2048,
    maxBufferSize: 2048,
    minStorageBufferOffsetAlignment: 256,
    maxComputeWorkgroupsPerDimension: 8,
  });
  const got = await esmfold2ConfidencePairInit(constrained, input, weights);
  assert.deepEqual(constrained.stats.violations, []);
  assert.ok(constrained.stats.maxBufferAllocated <= 2048);
  assert.ok(constrained.stats.maxStorageBindingSize <= 2048);
  assert.ok(constrained.stats.maxWorkgroupX <= 8);
  assert.ok(constrained.stats.maxWorkgroupY <= 8);
  assert.deepEqual(got, baseline);

  // Also test the on-device `normed` (4x s -> z) + `keepOnDevice: true` -> `esmfold2ConfidenceReadouts` handoff.
  const dInputs = 24;
  const fullWeights = {
    ...weights,
    singleInputs: dInputs,
    singleChannels: 16,
    paeBins: 32,
    sToZ: seeded(dInputs * channels, 512),
    sToZTranspose: seeded(dInputs * channels, 513),
    sToZProdIn1: seeded(dInputs * channels, 514),
    sToZProdIn2: seeded(dInputs * channels, 515),
    poolingAttention: seeded(channels, 516),
    poolingOutput: seeded(channels * 16, 517),
    pae: seeded(channels * 32, 518),
  };
  const normed = seeded(tokens * dInputs, 519);
  const tokenMask = new Float32Array(tokens).fill(1);
  tokenMask[tokens - 1] = 0;

  const baseDevice = createLimitCheckingDevice();
  const baseInit = await esmfold2ConfidencePairInit(baseDevice, {
    tokens, pair: input.pair, normed, repCoordinates: input.repCoordinates, pairBias: input.pairBias,
  }, fullWeights);
  const baseReadouts = await esmfold2ConfidenceReadouts(baseDevice, {
    tokens, pair: baseInit, tokenMask,
  }, fullWeights);

  const tightDevice = createLimitCheckingDevice({
    maxStorageBufferBindingSize: 2048,
    maxBufferSize: 2048,
    minStorageBufferOffsetAlignment: 256,
    maxStorageBuffersPerShaderStage: 8,
    maxComputeWorkgroupsPerDimension: 8,
  });
  const tightAlloc = new GpuBufferAllocator(tightDevice);
  const onDevice = await esmfold2ConfidencePairInit(tightDevice, {
    tokens, pair: input.pair, normed, repCoordinates: input.repCoordinates, pairBias: input.pairBias,
  }, fullWeights, { allocator: tightAlloc, keepOnDevice: true });
  try {
    assert.ok(onDevice.segments !== undefined && onDevice.segments.length > 1);
    const gotReadouts = await esmfold2ConfidenceReadouts(tightDevice, {
      tokens, pairAllocation: onDevice, tokenMask,
    }, fullWeights, { allocator: tightAlloc });
    assert.deepEqual(tightDevice.stats.violations, []);
    assert.ok(tightDevice.stats.maxBufferAllocated <= 2048);
    assert.ok(tightDevice.stats.maxStorageBindingSize <= 2048);
    assert.ok(tightDevice.stats.maxStorageBindingsPerBindGroup <= 8);
    assert.ok(tightDevice.stats.maxWorkgroupX <= 8);
    assert.ok(tightDevice.stats.maxWorkgroupY <= 8);
    assert.deepEqual(gotReadouts.single, baseReadouts.single);
    assert.deepEqual(gotReadouts.paeLogits, baseReadouts.paeLogits);
  } finally {
    onDevice.release();
  }
  assert.equal(tightAlloc.snapshot().currentBytes, 0);
  assert.equal(tightDevice.stats.openErrorScopes, 0);
});

test("esmfold2ConfidencePairInit exercises multi-chunk sToZ (tStart > 0), fillPairBias, and pairSpill", async () => {
  // tokens=12, dInputs=16 (64 B/row), channels=8 (32 B/row) with maxStorage=512:
  // weights fit (w-rows=512 B, prodOut=256 B), while normed (768 B) forces sChunkTokens=8
  // (2 sToZ chunks: tStart=0, tStart=8) and pair (4608 B) forces 9 segments + multi-chunk fillPairBias.
  const tokens = 12;
  const channels = 8;
  const dInputs = 16;
  const edges = 7;
  const pairs = tokens * tokens;
  const pair = seeded(pairs * channels, 601);
  const pairBias = seeded(pairs * channels, 602);
  const normed = seeded(tokens * dInputs, 603);
  const repCoordinates = seeded(tokens * 3, 604);
  const weights = {
    pairChannels: channels,
    singleInputs: dInputs,
    zNormScale: seeded(channels, 605),
    zNormOffset: seeded(channels, 606),
    boundaries: Float32Array.from({ length: edges }, (_, i) => 0.05 * (i + 1)),
    distanceEmbedding: seeded((edges + 1) * channels, 607),
    sToZ: seeded(dInputs * channels, 608),
    sToZTranspose: seeded(dInputs * channels, 609),
    sToZProdIn1: seeded(dInputs * channels, 610),
    sToZProdIn2: seeded(dInputs * channels, 611),
    sToZProdOut: seeded(channels * channels, 612),
  };

  const baseline = await esmfold2ConfidencePairInit(createLimitCheckingDevice(), {
    tokens, pair, normed, repCoordinates, pairBias,
  }, weights);

  const tiny = createLimitCheckingDevice({
    maxStorageBufferBindingSize: 512,
    maxBufferSize: 512,
    minStorageBufferOffsetAlignment: 256,
    maxStorageBuffersPerShaderStage: 8,
    maxComputeWorkgroupsPerDimension: 8,
  });
  const alloc = new GpuBufferAllocator(tiny);
  const pieceBytes = 512;
  const pieces = [];
  for (let off = 0; off < pair.byteLength; off += pieceBytes) {
    const count = Math.min(pieceBytes, pair.byteLength - off);
    pieces.push(new Float32Array(pair.buffer.slice(pair.byteOffset + off, pair.byteOffset + off + count)));
  }
  const pairSpill = new HostSpill(pair.byteLength, pieceBytes, pieces);
  const seenFillCalls = [];
  const got = await esmfold2ConfidencePairInit(tiny, {
    tokens,
    pairSpill,
    normed,
    repCoordinates,
    fillPairBias: async (start, rows, target) => {
      seenFillCalls.push({ start, rows });
      tiny.queue.writeBuffer(
        target.buffer, 0,
        pairBias.buffer, pairBias.byteOffset + start * channels * 4, rows * channels * 4,
      );
    },
  }, weights, { allocator: alloc });

  assert.deepEqual(tiny.stats.violations, []);
  assert.ok(tiny.stats.maxBufferAllocated <= 512);
  assert.ok(tiny.stats.maxStorageBindingSize <= 512);
  assert.ok(seenFillCalls.length > 1, "fillPairBias should run across multiple chunks");
  assert.deepEqual(got, baseline);
  assert.equal(alloc.snapshot().currentBytes, 0);
  assert.equal(tiny.stats.openErrorScopes, 0);
});

test("esmfold2ConfidenceFold end-to-end under tight limits (spillInitial false & true) and chunked pLDDT", async () => {
  // All weights fit <= 2560 B (plddtWeight = 4*8*20*4 = 2560 B), while pair (4608 B),
  // paeOut (9216 B), and plddtOut (3840 B) all exceed maxStorage/maxBufferSize=3072 B.
  const tokens = 12;
  const atoms = 48;
  const dPair = 8;
  const dSingle = 8;
  const dInputs = 12;
  const paeBins = 16;
  const plddtBins = 20;
  const maxAtomsPerToken = 4;
  const pairs = tokens * tokens;
  const edges = 15;

  const sInputs = seeded(tokens * dInputs, 701);
  const pair = seeded(pairs * dPair, 702);
  const pairBias = seeded(pairs * dPair, 703);
  const coordinates = seeded(atoms * 3, 704);
  const atomToToken = Int32Array.from({ length: atoms }, (_, a) => Math.floor(a / 4));
  const repAtom = Int32Array.from({ length: tokens }, (_, t) => t * 4);
  const atomMask = new Float32Array(atoms).fill(1);
  atomMask[atoms - 1] = 0;
  const tokenMask = new Float32Array(tokens).fill(1);
  tokenMask[tokens - 1] = 0;
  const asymId = new Int32Array(tokens);

  const weights = {
    pairChannels: dPair,
    singleChannels: dSingle,
    singleInputs: dInputs,
    paeBins,
    plddtBins,
    maxAtomsPerToken,
    sInputsNormScale: seeded(dInputs, 705),
    sInputsNormOffset: seeded(dInputs, 706),
    zNormScale: seeded(dPair, 707),
    zNormOffset: seeded(dPair, 708),
    boundaries: Float32Array.from({ length: edges }, (_, i) => 0.05 * (i + 1)),
    distanceEmbedding: seeded((edges + 1) * dPair, 709),
    sToZ: seeded(dInputs * dPair, 710),
    sToZTranspose: seeded(dInputs * dPair, 711),
    sToZProdIn1: seeded(dInputs * dPair, 712),
    sToZProdIn2: seeded(dInputs * dPair, 713),
    sToZProdOut: seeded(dPair * dPair, 714),
    poolingAttention: seeded(dPair, 715),
    poolingOutput: seeded(dPair * dSingle, 716),
    pae: seeded(dPair * paeBins, 717),
    plddtNormScale: seeded(dSingle, 718),
    plddtNormOffset: seeded(dSingle, 719),
    plddtWeight: seeded(maxAtomsPerToken * dSingle * plddtBins, 720),
    blocks: [],
  };

  // Stub Esmfold2TrunkGpu.prototype.run with a deterministic in-place scale+bias update on state.buffer
  // so esmfold2ConfidenceFold exercises initial copy/spill, residual add, readouts, and chunked pLDDT end-to-end.
  const origRun = Esmfold2TrunkGpu.prototype.run;
  Esmfold2TrunkGpu.prototype.run = async function stubTrunkRun(state) {
    const bufs = state.buffer.segments !== undefined
      ? state.buffer.segments.map((s) => s.buffer)
      : [state.buffer.buffer];
    let elem = 0;
    for (const b of bufs) {
      const view = new Float32Array(b._data);
      for (let i = 0; i < view.length; i += 1) {
        view[i] = Math.fround(view[i] * 0.5 + 0.01 * ((elem % 7) - 3));
        elem += 1;
      }
    }
  };
  try {
    const baseDev = createLimitCheckingDevice();
    const baseAlloc = new GpuBufferAllocator(baseDev);
    const baseRes = await esmfold2ConfidenceFold(baseDev, {
      tokens, atoms, sInputs, pair, coordinates, repAtom,
      atomToToken, atomMask, tokenMask, pairBias, asymId,
      spillInitial: false,
    }, weights, { allocator: baseAlloc });
    assert.equal(baseAlloc.snapshot().currentBytes, 0);

    for (const spillInitial of [false, true]) {
      const tight = createLimitCheckingDevice({
        maxStorageBufferBindingSize: 3072,
        maxBufferSize: 3072,
        minStorageBufferOffsetAlignment: 256,
        maxStorageBuffersPerShaderStage: 8,
        maxComputeWorkgroupsPerDimension: 8,
      });
      const tightAlloc = new GpuBufferAllocator(tight);
      let released = false;
      const got = await esmfold2ConfidenceFold(tight, {
        tokens, atoms, sInputs, pair, coordinates, repAtom,
        atomToToken, atomMask, tokenMask, pairBias, asymId,
        spillInitial,
        releaseInputs: () => { released = true; },
      }, weights, { allocator: tightAlloc });
      assert.equal(released, true);
      assert.deepEqual(tight.stats.violations, []);
      assert.ok(tight.stats.maxBufferAllocated <= 3072);
      assert.ok(tight.stats.maxStorageBindingSize <= 3072);
      assert.ok(tight.stats.maxStorageBindingsPerBindGroup <= 8);
      assert.ok(tight.stats.maxWorkgroupX <= 8);
      assert.ok(tight.stats.maxWorkgroupY <= 8);
      assert.deepEqual(got.single, baseRes.single);
      assert.deepEqual(got.paeLogits, baseRes.paeLogits);
      assert.deepEqual(got.plddtPerAtom, baseRes.plddtPerAtom);
      assert.deepEqual(got.plddt, baseRes.plddt);
      assert.equal(got.ptm, baseRes.ptm);
      assert.equal(tightAlloc.snapshot().currentBytes, 0);
      assert.equal(tight.stats.openErrorScopes, 0);
    }

    // Independent CPU reference check for pLDDT logits & per-atom categorical mean.
    const normedSingle = layerNorm(baseRes.single, tokens, dSingle, weights.plddtNormScale, weights.plddtNormOffset);
    const cpuPlddtLogits = new Float32Array(atoms * plddtBins);
    let slot = 0;
    for (let atom = 0; atom < atoms; atom += 1) {
      if (atom > 0 && atomToToken[atom] !== atomToToken[atom - 1]) slot = 0;
      const tbl = Math.min(slot, maxAtomsPerToken - 1);
      slot += 1;
      const sOff = atomToToken[atom] * dSingle;
      for (let bin = 0; bin < plddtBins; bin += 1) {
        let sum = 0;
        for (let c = 0; c < dSingle; c += 1) {
          sum += normedSingle[sOff + c] * weights.plddtWeight[tbl * dSingle * plddtBins + c * plddtBins + bin];
        }
        cpuPlddtLogits[atom * plddtBins + bin] = sum;
      }
    }
    const cpuPlddtPerAtom = categoricalMean(cpuPlddtLogits, atoms, plddtBins, 0, 1);
    assertClose(baseRes.plddtPerAtom, cpuPlddtPerAtom, 1e-5, "plddtPerAtom vs CPU reference");
  } finally {
    Esmfold2TrunkGpu.prototype.run = origRun;
  }
});

test("error paths release all GPU allocations and balance validation error scopes", async () => {
  // 1. Mid-allocation failure inside poolHeld (esmfold2ConfidenceReadouts) must leak 0 bytes.
  {
    const fixture = makeReadoutFixture({ tokens: 4, channels: 16, single: 16, paeBins: 32, seed: 801 });
    const dev = createLimitCheckingDevice();
    const alloc = new GpuBufferAllocator(dev);
    const origCreate = dev.createBuffer.bind(dev);
    dev.createBuffer = (desc) => {
      if (desc.label === "ef2-conf.single") throw new Error("simulated OOM on poolHeld");
      return origCreate(desc);
    };
    await assert.rejects(
      esmfold2ConfidenceReadouts(dev, {
        tokens: fixture.tokens, pair: fixture.pair, tokenMask: fixture.tokenMask,
      }, fixture.weights, { allocator: alloc }),
      /simulated OOM on poolHeld/,
    );
    assert.equal(alloc.snapshot().currentBytes, 0);
    assert.equal(dev.stats.openErrorScopes, 0);
  }

  // 2. Synchronous throw in device.queue.submit must still pop the validation error scope and free buffers.
  {
    const fixture = makeReadoutFixture({ tokens: 4, channels: 16, single: 16, paeBins: 32, seed: 802 });
    const dev = createLimitCheckingDevice();
    const alloc = new GpuBufferAllocator(dev);
    dev.queue.submit = () => { throw new Error("simulated submit failure"); };
    await assert.rejects(
      esmfold2ConfidenceReadouts(dev, {
        tokens: fixture.tokens, pair: fixture.pair, tokenMask: fixture.tokenMask,
      }, fixture.weights, { allocator: alloc }),
      /simulated submit failure/,
    );
    assert.equal(alloc.snapshot().currentBytes, 0);
    assert.equal(dev.stats.openErrorScopes, 0);
  }

  // 3. Failure during stackPair allocation or pLDDT held allocation in esmfold2ConfidenceFold leaks 0 bytes.
  const tokens = 4;
  const atoms = 8;
  const dPair = 16;
  const dSingle = 16;
  const dInputs = 16;
  const paeBins = 16;
  const plddtBins = 16;
  const maxAtomsPerToken = 4;
  const pairs = tokens * tokens;
  const edges = 7;
  const foldInput = {
    tokens,
    atoms,
    sInputs: seeded(tokens * dInputs, 803),
    pair: seeded(pairs * dPair, 804),
    pairBias: seeded(pairs * dPair, 805),
    coordinates: seeded(atoms * 3, 806),
    atomToToken: Int32Array.from({ length: atoms }, (_, a) => Math.floor(a / 2)),
    repAtom: Int32Array.from({ length: tokens }, (_, t) => t * 2),
    atomMask: new Float32Array(atoms).fill(1),
    tokenMask: new Float32Array(tokens).fill(1),
    asymId: new Int32Array(tokens),
    spillInitial: false,
  };
  const foldWeights = {
    pairChannels: dPair,
    singleChannels: dSingle,
    singleInputs: dInputs,
    paeBins,
    plddtBins,
    maxAtomsPerToken,
    sInputsNormScale: seeded(dInputs, 807),
    sInputsNormOffset: seeded(dInputs, 808),
    zNormScale: seeded(dPair, 809),
    zNormOffset: seeded(dPair, 810),
    boundaries: Float32Array.from({ length: edges }, (_, i) => 0.1 * (i + 1)),
    distanceEmbedding: seeded((edges + 1) * dPair, 811),
    sToZ: seeded(dInputs * dPair, 812),
    sToZTranspose: seeded(dInputs * dPair, 813),
    sToZProdIn1: seeded(dInputs * dPair, 814),
    sToZProdIn2: seeded(dInputs * dPair, 815),
    sToZProdOut: seeded(dPair * dPair, 816),
    poolingAttention: seeded(dPair, 817),
    poolingOutput: seeded(dPair * dSingle, 818),
    pae: seeded(dPair * paeBins, 819),
    plddtNormScale: seeded(dSingle, 820),
    plddtNormOffset: seeded(dSingle, 821),
    plddtWeight: seeded(maxAtomsPerToken * dSingle * plddtBins, 822),
    blocks: [],
  };

  const origRun = Esmfold2TrunkGpu.prototype.run;
  Esmfold2TrunkGpu.prototype.run = async () => {};
  try {
    for (const failLabel of ["ef2-conf.stack-pair", "ef2-conf.plddt-logits"]) {
      const dev = createLimitCheckingDevice();
      const alloc = new GpuBufferAllocator(dev);
      const origCreate = dev.createBuffer.bind(dev);
      dev.createBuffer = (desc) => {
        if (desc.label === failLabel) throw new Error(`simulated OOM on ${failLabel}`);
        return origCreate(desc);
      };
      await assert.rejects(
        esmfold2ConfidenceFold(dev, foldInput, foldWeights, { allocator: alloc }),
        new RegExp(`simulated OOM on ${failLabel.replace(".", "\\.")}`),
      );
      assert.equal(alloc.snapshot().currentBytes, 0, `leaked GPU bytes after failure on ${failLabel}`);
      assert.equal(dev.stats.openErrorScopes, 0);
    }
  } finally {
    Esmfold2TrunkGpu.prototype.run = origRun;
  }
});
