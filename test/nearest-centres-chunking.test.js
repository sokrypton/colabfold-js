import assert from "node:assert/strict";
import test from "node:test";
import { paddedCodeWords } from "../shared/input/a3m-features.js";
import { assignNearestCentres } from "../webgpu/input/nearest-centres.js";

globalThis.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUBufferUsage ??= {
  MAP_READ: 1,
  MAP_WRITE: 2,
  COPY_SRC: 4,
  COPY_DST: 8,
  INDEX: 16,
  VERTEX: 32,
  UNIFORM: 64,
  STORAGE: 128,
};
globalThis.GPUMapMode ??= { READ: 1, WRITE: 2 };

/** Independent host reference for nearest-centre assignments and multimer tie masks. */
function referenceAssign(centreWords, extraWords, words, centreCount, rows, splitTies = false) {
  const best = new Uint16Array(rows);
  const tieWords = splitTies ? Math.ceil(centreCount / 32) : 0;
  const ties = splitTies ? new Uint32Array(rows * tieWords) : undefined;
  const scores = new Int32Array(centreCount);
  for (let row = 0; row < rows; row += 1) {
    const extraBase = row * words;
    let bestCentre = 0;
    let bestScore = -1;
    for (let centre = 0; centre < centreCount; centre += 1) {
      const centreBase = centre * words;
      let score = 0;
      for (let word = 0; word < words; word += 1) {
        const diff = centreWords[centreBase + word] ^ extraWords[extraBase + word];
        const zeros = ~(((diff & 0x7f7f7f7f) + 0x7f7f7f7f) | diff) & 0x80808080;
        score += ((zeros >>> 7) & 1) + ((zeros >>> 15) & 1)
          + ((zeros >>> 23) & 1) + ((zeros >>> 31) & 1);
      }
      if (score > bestScore) {
        bestScore = score;
        bestCentre = centre;
      }
      scores[centre] = score;
    }
    best[row] = bestCentre;
    if (splitTies) {
      for (let centre = 0; centre < centreCount; centre += 1) {
        if (scores[centre] === bestScore) {
          ties[row * tieWords + (centre >>> 5)] |= 1 << (centre & 31);
        }
      }
    }
  }
  return { best, ties, tieWords };
}

/** Deterministic alignment case; `duplicate > 0` duplicates centres to force exact ties. */
function makeSearch({ length, centres, rows, duplicate = 0, seed = 1, splitTies = false }) {
  let state = seed >>> 0;
  const next = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  const encoded = new Uint8Array((centres + rows) * length);
  for (let i = 0; i < encoded.length; i += 1) encoded[i] = Math.floor(next() * 23);
  const centerCodes = new Uint8Array(centres * length);
  for (let centre = 0; centre < centres; centre += 1) {
    const from = duplicate > 0 ? (centre % duplicate) : centre;
    centerCodes.set(encoded.subarray(from * length, (from + 1) * length), centre * length);
  }
  const extras = Array.from({ length: rows }, (_, i) => centres + i);
  const padded = paddedCodeWords(centerCodes, encoded, extras, centres, length);
  return { ...padded, centres, splitTies };
}

/** Exact emulation of the nearest-centres WGSL compute kernel on mock GPU buffers. */
function executeNearestCentresKernel(bindGroup, dynamicOffset, workgroupsX) {
  const byBinding = new Map(bindGroup.entries.map((entry) => [entry.binding, entry.resource]));
  const centreBuf = new Uint32Array(byBinding.get(0).buffer.bytes.buffer);
  const extraBuf = new Uint32Array(byBinding.get(1).buffer.bytes.buffer);
  const paramBuf = new Uint32Array(byBinding.get(2).buffer.bytes.buffer, dynamicOffset, 8);
  const assignBuf = new Uint32Array(byBinding.get(3).buffer.bytes.buffer);
  const tieBuf = new Uint32Array(byBinding.get(4).buffer.bytes.buffer);

  const [rows, centres, words, rowOffset, centreOffset, outputOffset, tieWords, tieOffset] = paramBuf;
  const scores = new Uint32Array(centres);
  for (let row = 0; row < workgroupsX; row += 1) {
    if (row >= rows) continue;
    const extraBase = rowOffset + row * words;
    let bestKey = 0;
    for (let centre = 0; centre < centres; centre += 1) {
      const centreBase = centreOffset + centre * words;
      let score = 0;
      for (let word = 0; word < words; word += 1) {
        const diff = centreBuf[centreBase + word] ^ extraBuf[extraBase + word];
        const zeros = ~(((diff & 0x7f7f7f7f) + 0x7f7f7f7f) | diff) & 0x80808080;
        score += ((zeros >>> 7) & 1) + ((zeros >>> 15) & 1)
          + ((zeros >>> 23) & 1) + ((zeros >>> 31) & 1);
      }
      const key = (((score << 16) >>> 0) | (0xffff - centre)) >>> 0;
      if (key > bestKey) bestKey = key;
      if (tieWords > 0) scores[centre] = score;
    }
    assignBuf[outputOffset + row] = 0xffff - (bestKey & 0xffff);
    const top = bestKey >>> 16;
    for (let word = 0; word < tieWords; word += 1) {
      let bits = 0;
      for (let bit = 0; bit < 32; bit += 1) {
        const centre = word * 32 + bit;
        if (centre < centres && scores[centre] === top) bits = (bits | (1 << bit)) >>> 0;
      }
      tieBuf[tieOffset + row * tieWords + word] = bits;
    }
  }
}

/**
 * Realistic mock WebGPU device enforcing `maxComputeWorkgroupsPerDimension`,
 * `maxStorageBufferBindingSize`, and `maxBufferSize` just like real WebGPU:
 * limit violations record a validation error and cause submit to skip execution
 * (leaving output/readback buffers zeroed).
 */
function createMockDevice({
  maxComputeWorkgroupsPerDimension = 65535,
  maxStorageBufferBindingSize = 128 * 1024 * 1024,
  maxBufferSize = 256 * 1024 * 1024,
  minUniformBufferOffsetAlignment = 256,
  injectValidationError = null,
} = {}) {
  const limits = {
    maxComputeWorkgroupsPerDimension,
    maxStorageBufferBindingSize,
    maxBufferSize,
    minUniformBufferOffsetAlignment,
  };
  const scopes = [];
  const validationErrors = [];
  const stats = {
    submits: 0,
    dispatches: 0,
    buffersCreated: 0,
    buffersDestroyed: 0,
    maxBufferSizeSeen: 0,
    maxStorageBindingSizeSeen: 0,
    maxWorkgroupsXSeen: 0,
    errorScopesPushed: 0,
    errorScopesPopped: 0,
  };

  function recordValidationError(message) {
    validationErrors.push(message);
    for (let i = scopes.length - 1; i >= 0; i -= 1) {
      if (scopes[i].filter === "validation") {
        if (scopes[i].error === null) scopes[i].error = { message };
        return;
      }
    }
  }

  const device = {
    limits,
    validationErrors,
    stats,
    get openErrorScopes() { return scopes.length; },
    pushErrorScope(filter) {
      stats.errorScopesPushed += 1;
      scopes.push({ filter, error: null });
    },
    popErrorScope() {
      stats.errorScopesPopped += 1;
      const scope = scopes.pop();
      assert.ok(scope !== undefined, "popErrorScope without matching pushErrorScope");
      return Promise.resolve(scope.error);
    },
    createBindGroupLayout(descriptor) {
      return { descriptor };
    },
    createPipelineLayout(descriptor) {
      return { descriptor };
    },
    createShaderModule(descriptor) {
      return { descriptor };
    },
    async createComputePipelineAsync(descriptor) {
      return { descriptor };
    },
    createBuffer({ label, size, usage }) {
      stats.buffersCreated += 1;
      stats.maxBufferSizeSeen = Math.max(stats.maxBufferSizeSeen, size);
      let valid = true;
      if (size > limits.maxBufferSize) {
        recordValidationError(`Buffer "${label}" size (${size}) exceeds maxBufferSize (${limits.maxBufferSize})`);
        valid = false;
      }
      if (size % 4 !== 0) {
        recordValidationError(`Buffer "${label}" size (${size}) is not a multiple of 4`);
        valid = false;
      }
      const bytes = new Uint8Array(Math.max(4, size));
      let mapped = false;
      let destroyed = false;
      return {
        label,
        size,
        usage,
        bytes,
        get valid() { return valid && !destroyed; },
        async mapAsync() {
          mapped = true;
        },
        getMappedRange() {
          assert.ok(mapped, "getMappedRange called on unmapped buffer");
          return bytes.buffer;
        },
        unmap() {
          mapped = false;
        },
        destroy() {
          if (!destroyed) {
            destroyed = true;
            stats.buffersDestroyed += 1;
          }
        },
      };
    },
    createBindGroup({ layout, entries }) {
      let valid = true;
      if (injectValidationError !== null) {
        recordValidationError(injectValidationError);
        valid = false;
      }
      const layoutByBinding = new Map(layout.descriptor.entries.map((e) => [e.binding, e]));
      for (const entry of entries) {
        const { buffer, offset = 0, size } = entry.resource;
        if (!buffer.valid) {
          recordValidationError(`BindGroup entry ${entry.binding} references invalid buffer "${buffer.label}"`);
          valid = false;
          continue;
        }
        const boundSize = size ?? (buffer.size - offset);
        const layoutEntry = layoutByBinding.get(entry.binding);
        const bufferType = layoutEntry?.buffer?.type;
        if (bufferType === "storage" || bufferType === "read-only-storage") {
          stats.maxStorageBindingSizeSeen = Math.max(stats.maxStorageBindingSizeSeen, boundSize);
          if (boundSize > limits.maxStorageBufferBindingSize) {
            recordValidationError(
              `Storage binding ${entry.binding} ("${buffer.label}") size (${boundSize}) `
              + `exceeds maxStorageBufferBindingSize (${limits.maxStorageBufferBindingSize})`,
            );
            valid = false;
          }
        }
      }
      return { layout, entries, valid };
    },
    createCommandEncoder() {
      let encoderValid = true;
      const dispatches = [];
      const copies = [];
      return {
        beginComputePass() {
          let currentBindGroup = null;
          let currentDynamicOffset = 0;
          return {
            setPipeline() {},
            setBindGroup(index, bindGroup, dynamicOffsets = []) {
              assert.equal(index, 0);
              currentBindGroup = bindGroup;
              currentDynamicOffset = dynamicOffsets[0] ?? 0;
              if (!bindGroup.valid) {
                encoderValid = false;
                return;
              }
              if (currentDynamicOffset % limits.minUniformBufferOffsetAlignment !== 0) {
                recordValidationError(
                  `Dynamic uniform offset (${currentDynamicOffset}) not aligned to ${limits.minUniformBufferOffsetAlignment}`,
                );
                encoderValid = false;
              }
              const paramEntry = bindGroup.entries.find((e) => e.binding === 2);
              const paramSize = paramEntry.resource.size ?? paramEntry.resource.buffer.size;
              if (currentDynamicOffset + paramSize > paramEntry.resource.buffer.size) {
                recordValidationError(
                  `Dynamic uniform offset (${currentDynamicOffset}) + size (${paramSize}) exceeds buffer size`,
                );
                encoderValid = false;
              }
            },
            dispatchWorkgroups(x, y = 1, z = 1) {
              stats.dispatches += 1;
              stats.maxWorkgroupsXSeen = Math.max(stats.maxWorkgroupsXSeen, x);
              if (x > limits.maxComputeWorkgroupsPerDimension
                || y > limits.maxComputeWorkgroupsPerDimension
                || z > limits.maxComputeWorkgroupsPerDimension) {
                recordValidationError(
                  `dispatchWorkgroups(${x}, ${y}, ${z}) exceeds maxComputeWorkgroupsPerDimension `
                  + `(${limits.maxComputeWorkgroupsPerDimension})`,
                );
                encoderValid = false;
              }
              dispatches.push({
                bindGroup: currentBindGroup,
                dynamicOffset: currentDynamicOffset,
                x,
              });
            },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          if (!src.valid || !dst.valid) {
            encoderValid = false;
            return;
          }
          if (srcOffset + size > src.size || dstOffset + size > dst.size) {
            recordValidationError(
              `copyBufferToBuffer out of bounds (${src.label} -> ${dst.label}, size=${size})`,
            );
            encoderValid = false;
            return;
          }
          copies.push({ src, srcOffset, dst, dstOffset, size });
        },
        finish() {
          return { valid: encoderValid, dispatches, copies };
        },
      };
    },
    queue: {
      writeBuffer(buffer, bufferOffset, data, dataOffset, size) {
        if (!buffer.valid) {
          recordValidationError(`writeBuffer onto invalid buffer "${buffer.label}"`);
          return;
        }
        let srcBytes;
        if (ArrayBuffer.isView(data)) {
          const elemBytes = data.BYTES_PER_ELEMENT;
          const byteStart = data.byteOffset + (dataOffset ?? 0) * elemBytes;
          const byteLen = size !== undefined ? size * elemBytes : data.byteLength - (dataOffset ?? 0) * elemBytes;
          srcBytes = new Uint8Array(data.buffer, byteStart, byteLen);
        } else {
          const byteStart = dataOffset ?? 0;
          const byteLen = size ?? (data.byteLength - byteStart);
          srcBytes = new Uint8Array(data, byteStart, byteLen);
        }
        if (bufferOffset + srcBytes.byteLength > buffer.size) {
          recordValidationError(
            `writeBuffer(${bufferOffset}, ${srcBytes.byteLength}) exceeds "${buffer.label}" size (${buffer.size})`,
          );
          return;
        }
        buffer.bytes.set(srcBytes, bufferOffset);
      },
      submit(commandBuffers) {
        stats.submits += 1;
        for (const cmd of commandBuffers) {
          // Real WebGPU skips execution of invalid command buffers.
          if (!cmd.valid) continue;
          for (const dispatch of cmd.dispatches) {
            executeNearestCentresKernel(dispatch.bindGroup, dispatch.dynamicOffset, dispatch.x);
          }
          for (const copy of cmd.copies) {
            copy.dst.bytes.set(
              copy.src.bytes.subarray(copy.srcOffset, copy.srcOffset + copy.size),
              copy.dstOffset,
            );
          }
        }
      },
    },
  };
  return device;
}

function assertExactParity(actual, expected, label) {
  assert.equal(actual.length, expected.length, `${label}: search count`);
  for (let i = 0; i < expected.length; i += 1) {
    assert.deepEqual(actual[i].best, expected[i].best, `${label}[${i}].best`);
    assert.equal(actual[i].tieWords, expected[i].tieWords, `${label}[${i}].tieWords`);
    assert.deepEqual(actual[i].ties, expected[i].ties, `${label}[${i}].ties`);
  }
}

test("chunks multi-recycle searches under tight workgroup and storage-binding limits (monomer & multimer)", async () => {
  for (const splitTies of [false, true]) {
    // length=15 -> words=4 (16 B/row); centres=8 -> 128 B/recycle (3 recycles = 384 B > 256 B);
    // rows=10 -> 160 B/recycle (3 recycles = 480 B > 256 B) and 10 > maxWorkgroups=4.
    const searches = [
      makeSearch({ length: 15, centres: 8, rows: 10, duplicate: splitTies ? 3 : 0, seed: 11, splitTies }),
      makeSearch({ length: 15, centres: 8, rows: 10, duplicate: splitTies ? 4 : 0, seed: 23, splitTies }),
      makeSearch({ length: 15, centres: 8, rows: 10, duplicate: splitTies ? 2 : 0, seed: 37, splitTies }),
    ];
    const expected = searches.map((s) =>
      referenceAssign(s.centreWords, s.extraWords, s.words, s.centres, s.rows, s.splitTies));

    // Control: verify non-trivial answers (not all zeros) and actual ties in multimer mode.
    for (const ref of expected) {
      assert.ok(new Set(ref.best).size > 1, "expected non-trivial distinct centres");
    }
    if (splitTies) {
      const hasTie = expected.some((ref) => {
        for (let r = 0; r < ref.best.length; r += 1) {
          let v = ref.ties[r * ref.tieWords];
          let pop = 0;
          while (v !== 0) { pop += 1; v &= v - 1; }
          if (pop > 1) return true;
        }
        return false;
      });
      assert.ok(hasTie, "expected at least one tied row for multimer control");
    }

    const device = createMockDevice({
      maxComputeWorkgroupsPerDimension: 4,
      maxStorageBufferBindingSize: 256,
      maxBufferSize: 512,
      minUniformBufferOffsetAlignment: 64,
    });
    const actual = await assignNearestCentres(device, searches);

    assert.deepEqual(device.validationErrors, []);
    assert.ok(device.stats.maxWorkgroupsXSeen <= 4);
    assert.ok(device.stats.maxStorageBindingSizeSeen <= 256);
    assert.ok(device.stats.maxBufferSizeSeen <= 512);
    assert.ok(device.stats.submits > 1, "expected multiple chunked submits");
    assert.equal(device.stats.buffersDestroyed, device.stats.buffersCreated);
    assert.equal(device.openErrorScopes, 0);
    assertExactParity(actual, expected, splitTies ? "multimer" : "monomer");
  }
});

test("slices a single search when its extras, tieBuffer, or readback exceeds device limits", async () => {
  // Case 1: single search extras = 10 * 64 = 640 B > 256 B (workgroup limit is generous).
  {
    const search = makeSearch({ length: 61, centres: 4, rows: 10, duplicate: 2, seed: 41, splitTies: true });
    const expected = [referenceAssign(
      search.centreWords, search.extraWords, search.words, search.centres, search.rows, true,
    )];
    const device = createMockDevice({
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 256,
      maxBufferSize: 512,
      minUniformBufferOffsetAlignment: 32,
    });
    const actual = await assignNearestCentres(device, [search]);
    assert.deepEqual(device.validationErrors, []);
    assert.ok(device.stats.maxStorageBindingSizeSeen <= 256);
    assert.ok(device.stats.submits >= 3);
    assert.equal(device.stats.buffersDestroyed, device.stats.buffersCreated);
    assertExactParity(actual, expected, "single-search extras slice");
  }

  // Case 2: tieBuffer exceeds maxStorageBufferBindingSize while extras fits,
  // and readback (output + ties) is tight against maxBufferSize.
  {
    // centres=65 -> tieWords=3 (12 B/row); words=1 (4 B/row); centres=260 B;
    // rows=30 -> extras=120 B (fits), ties=360 B (> 288 B), readback=480 B (> 288 B).
    const search = makeSearch({ length: 4, centres: 65, rows: 30, duplicate: 5, seed: 53, splitTies: true });
    const expected = [referenceAssign(
      search.centreWords, search.extraWords, search.words, search.centres, search.rows, true,
    )];
    const device = createMockDevice({
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 288,
      maxBufferSize: 288,
      minUniformBufferOffsetAlignment: 32,
    });
    const actual = await assignNearestCentres(device, [search]);
    assert.deepEqual(device.validationErrors, []);
    assert.ok(device.stats.maxStorageBindingSizeSeen <= 288);
    assert.ok(device.stats.maxBufferSizeSeen <= 288);
    assert.ok(device.stats.submits >= 2);
    assert.equal(device.stats.buffersDestroyed, device.stats.buffersCreated);
    assertExactParity(actual, expected, "tieBuffer & readback slice");
  }

  // Case 3: combined centres across recycles exceeds maxStorageBufferBindingSize
  // even when extras, ties, and rows easily fit.
  {
    // length=16 -> 16 B/row; centres=12 -> 192 B/recycle (3 recycles = 576 B > 256 B);
    // rows=2 -> extras=32 B/recycle (3 recycles = 96 B <= 256 B).
    const searches = [
      makeSearch({ length: 16, centres: 12, rows: 2, seed: 59, splitTies: false }),
      makeSearch({ length: 16, centres: 12, rows: 2, seed: 61, splitTies: false }),
      makeSearch({ length: 16, centres: 12, rows: 2, seed: 67, splitTies: false }),
    ];
    const expected = searches.map((s) =>
      referenceAssign(s.centreWords, s.extraWords, s.words, s.centres, s.rows, false));
    const device = createMockDevice({
      maxComputeWorkgroupsPerDimension: 65535,
      maxStorageBufferBindingSize: 256,
      maxBufferSize: 512,
      minUniformBufferOffsetAlignment: 32,
    });
    const actual = await assignNearestCentres(device, searches);
    assert.deepEqual(device.validationErrors, []);
    assert.ok(device.stats.maxStorageBindingSizeSeen <= 256);
    assert.equal(device.stats.submits, 3);
    assert.equal(device.stats.buffersDestroyed, device.stats.buffersCreated);
    assertExactParity(actual, expected, "multi-recycle centres overflow");
  }
});

test("rejects a single search whose centres alone exceed maxStorageBufferBindingSize", async () => {
  const search = makeSearch({ length: 16, centres: 20, rows: 2, seed: 69, splitTies: false });
  const device = createMockDevice({ maxStorageBufferBindingSize: 256 });
  await assert.rejects(
    assignNearestCentres(device, [search]),
    (err) => err instanceof RangeError && /storage binding limit/.test(err.message),
  );
  assert.equal(device.stats.submits, 0);
});

test("keeps a single submit with zero extra dispatches when all searches fit", async () => {
  const searches = [
    makeSearch({ length: 20, centres: 12, rows: 16, seed: 71, splitTies: false }),
    makeSearch({ length: 20, centres: 12, rows: 16, duplicate: 4, seed: 73, splitTies: true }),
    makeSearch({ length: 20, centres: 12, rows: 16, seed: 79, splitTies: false }),
  ];
  const expected = searches.map((s) =>
    referenceAssign(s.centreWords, s.extraWords, s.words, s.centres, s.rows, s.splitTies));
  const device = createMockDevice();
  const actual = await assignNearestCentres(device, searches);

  assert.deepEqual(device.validationErrors, []);
  assert.equal(device.stats.submits, 1);
  assert.equal(device.stats.dispatches, searches.length);
  assert.equal(device.stats.buffersDestroyed, device.stats.buffersCreated);
  assert.equal(device.openErrorScopes, 0);
  assertExactParity(actual, expected, "single-chunk fast path");
});

test("surfaces WebGPU validation errors via pushErrorScope/popErrorScope instead of silent zeros", async () => {
  const search = makeSearch({ length: 16, centres: 8, rows: 6, seed: 83, splitTies: true });
  const device = createMockDevice({
    injectValidationError: "synthetic bind-group validation failure",
  });
  await assert.rejects(
    assignNearestCentres(device, [search]),
    /synthetic bind-group validation failure/,
  );
  assert.ok(device.stats.errorScopesPushed >= 1);
  assert.equal(device.stats.errorScopesPopped, device.stats.errorScopesPushed);
  assert.equal(device.openErrorScopes, 0);
  assert.equal(device.stats.buffersDestroyed, device.stats.buffersCreated);
});

test("handles empty and zero-row searches cleanly", async () => {
  const device = createMockDevice({
    maxComputeWorkgroupsPerDimension: 4,
    maxStorageBufferBindingSize: 256,
  });
  assert.deepEqual(await assignNearestCentres(device, []), []);

  const zeroMono = makeSearch({ length: 12, centres: 6, rows: 0, seed: 89, splitTies: false });
  const zeroMulti = makeSearch({ length: 12, centres: 6, rows: 0, seed: 91, splitTies: true });
  const nonEmpty = makeSearch({ length: 12, centres: 6, rows: 7, duplicate: 2, seed: 97, splitTies: true });
  const searches = [zeroMono, nonEmpty, zeroMulti];
  const expected = searches.map((s) =>
    referenceAssign(s.centreWords, s.extraWords, s.words, s.centres, s.rows, s.splitTies));

  const actual = await assignNearestCentres(device, searches);
  assert.deepEqual(device.validationErrors, []);
  assert.equal(device.stats.buffersDestroyed, device.stats.buffersCreated);
  assertExactParity(actual, expected, "mixed zero-row");
});
