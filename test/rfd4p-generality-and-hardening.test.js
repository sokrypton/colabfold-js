/**
 * Regression & generality suite for RFD4P clean-room model spec resolution and hardened JS/GPU/exporter paths.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';

import { resolveAutoencoderSpec, resolveRfd4pModelSpec, resolveTrunkSpec, toCpuNormType, toGpuNormType } from '../shared/rfd4p/model-spec.js';
import { noiseSchedule, sampleInitialNoise, scheduleTsrSafe, seededRng, simulationStep, tsrRatio } from '../shared/rfd4p/flow.js';
import { corruptBatch, sampleNoisedTargetBackbone } from '../shared/rfd4p/partial.js';
import { fetchSafetensors, fetchShardedWeights, parseSafetensors } from '../shared/rfd4p/safetensors.js';
import { pairFeatures, trunkCondFeatures, trunkSeqFeatures } from '../shared/rfd4p/features.js';
import { parseConditionSpecYaml } from '../shared/rfd4p/pipeline/spec.js';
import { parseCifBlock } from '../shared/rfd4p/pipeline/cif.js';
import { toCifString, toPdbString } from '../shared/rfd4p/output.js';
import { forwardTrunkCpu, generateRfd4pCpu, pairReprUpdate, triangleMultiplicativeUpdate } from '../cpu/rfd4p/reference.js';
import { encodeLatentsCpu, encoderSeqFeatures } from '../cpu/rfd4p/encoder.js';
import { decodeLatentsCpu, sequenceForDecoder } from '../cpu/rfd4p/decoder.js';
import { Rfd4pEngine } from '../webgpu/rfd4p/engine.js';
import { TokenBlocks, uploadTokenLayer } from '../webgpu/rfd4p/blocks.js';
import { Rfd4pTrunkGpu } from '../webgpu/rfd4p/trunk.js';
import { Rfd4pDecoderGpu } from '../webgpu/rfd4p/decoder.js';
import { Rfd4pEncoderGpu } from '../webgpu/rfd4p/encoder.js';
import { Rfd4pModelGL } from '../webgl/rfd4p/model.js';

function t(shape, fill = 0.05) {
  const len = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(len);
  for (let i = 0; i < len; i += 1) data[i] = ((i % 7) - 3) * fill + 0.02;
  return { data, shape };
}

function addTokenLayer(w, p, { D, C, P = 0, H = 2 }) {
  const add = (k, sh, f = 0.05) => { w[`${p}.${k}`] = t(sh, f); };
  for (const q of ['mhba.adaln', 'transition.adaln']) {
    add(`${q}.norm_cond.weight`, [C], 0.1); add(`${q}.to_gamma.0.weight`, [D, C]); add(`${q}.to_beta.weight`, [D, C]);
  }
  add('mhba.mha.node_norm.weight', [D], 0.1); add('mhba.mha.to_qkv.weight', [3 * D, D]); add('mhba.mha.to_g.weight', [D, D]);
  add('mhba.mha.q_layer_norm.weight', [D], 0.1); add('mhba.mha.k_layer_norm.weight', [D], 0.1);
  if (P > 0) { add('mhba.mha.pair_norm.weight', [P], 0.1); add('mhba.mha.to_bias.weight', [H, P]); }
  add('mhba.mha.to_out_node.weight', [D, D]);
  add('mhba.scale_output.to_adaln_zero_gamma.0.weight', [D, C]); add('transition.scale_output.to_adaln_zero_gamma.0.weight', [D, C]);
  add('transition.transition.swish_linear.0.weight', [8 * D, D]); add('transition.transition.linear_out.weight', [D, 4 * D]);
}

function addPairUpdate(w, p, { D, P, TRI }) {
  const add = (k, sh, f = 0.05) => { w[`${p}.${k}`] = t(sh, f); };
  add('layer_norm_in.weight', [D], 0.1); add('linear_x.weight', [2 * P, D]);
  for (const d of ['tri_mult_out', 'tri_mult_in']) {
    add(`${d}.layer_norm_in.weight`, [P], 0.1); add(`${d}.layer_norm_out.weight`, [TRI], 0.1);
    for (const s of ['a_p', 'a_g', 'b_p', 'b_g']) add(`${d}.linear_${s}.weight`, [TRI, P]);
    add(`${d}.linear_z.weight`, [P, TRI]); add(`${d}.linear_g.weight`, [P, P]);
  }
  add('transition_out.layer_norm.weight', [P], 0.1);
  add('transition_out.linear_1.weight', [2 * P, P]); add('transition_out.linear_2.weight', [P, 2 * P]);
}

function addCondTransitions(w, prefix, C) {
  for (const k of [1, 2]) {
    w[`${prefix}.transition_c_${k}.swish_linear.0.weight`] = t([4 * C, C]);
    w[`${prefix}.transition_c_${k}.linear_out.weight`] = t([C, 2 * C]);
  }
}

test('model-spec resolves generic trunk & separate AE specs with optional pair track and heads', () => {
  const full = resolveRfd4pModelSpec({
    config: {
      nn: {
        token_dim: 64, pair_repr_dim: 32, dim_cond: 16, nheads: 4, nlayers: 3, tri_mult_c: 24,
        pair_write: 'sum', tri_mult_gate: 'silu', norm_type: 'layernorm', n_residue_types: 21, latent_z_dim: 12,
        update_pair_repr: true, update_pair_repr_every_n: 2,
      },
      autoencoder_config: {
        nn_ae: {
          encoder: { token_dim: 48, dim_cond: 12, nheads: 3, nlayers: 2, pair_repr_dim: 16, update_pair_repr: true, latent_z_dim: 12 },
          decoder: { token_dim: 32, dim_cond: 8, nheads: 2, nlayers: 2, pair_repr_dim: 0, n_residue_types: 21, latent_z_dim: 12 },
        },
      },
    },
    weights: {
      'nn.ca_linear.1.weight': t([3, 64]),
      'nn.pair_update_layers.0.linear_x.weight': t([64, 64]),
      'autoencoder.encoder.pair_update_layers.0.linear_x.weight': t([32, 48]),
      'autoencoder.encoder.pair_to_single.0.linear.weight': t([48, 16]),
    },
  });
  assert.equal(full.trunk.D, 64); assert.equal(full.trunk.pairDim, 32);
  assert.equal(full.trunk.pairWrite, 'sum'); assert.equal(full.trunk.triMultGate, 'silu');
  assert.equal(toCpuNormType(full.trunk.normType), 'layer_norm');
  assert.equal(toGpuNormType(full.trunk.normType), 'ln');
  assert.deepEqual(full.trunk.hasPairUpdate, [true, false, false]);
  assert.deepEqual(full.trunk.heads, { sequenceReadout: false, insertion: false, recycling: false });
  assert.equal(full.encoder.D, 48); assert.equal(full.encoder.hasPairTrack, true); assert.equal(full.encoder.aePairDim, 16);
  assert.deepEqual(full.encoder.hasPairUpdate, [true, false]); assert.deepEqual(full.encoder.hasPairToSingle, [true, false]);
  assert.equal(full.decoder.D, 32); assert.equal(full.decoder.hasPairTrack, false); assert.equal(full.decoder.aePairDim, 0);
  assert.equal(resolveTrunkSpec({}, {}).D, 768);
  assert.equal(resolveAutoencoderSpec('decoder', {}, {}).hasPairTrack, false);
});

test('CPU trunk, triMultGate (sigmoid vs silu), pairWrite (hadamard vs sum), and optional AE pair track', () => {
  const n = 2; const D = 8; const P = 4; const C = 4; const TRI = 4; const H = 2; const nTypes = 20; const lat = 6;
  const w = {}; addPairUpdate(w, 'p', { D, P, TRI });
  const x = t([n, D], 0.3).data; const z0 = t([n * n, P], 0.2).data; const mask = new Uint8Array([1, 1]);
  const triSigm = triangleMultiplicativeUpdate(z0, new Uint8Array(n * n).fill(1), n, P, TRI, 'outgoing', w, 'p.tri_mult_out', 1e-5, 'sigmoid');
  const triSilu = triangleMultiplicativeUpdate(z0, new Uint8Array(n * n).fill(1), n, P, TRI, 'outgoing', w, 'p.tri_mult_out', 1e-5, 'silu');
  assert.notDeepEqual(Array.from(triSigm), Array.from(triSilu));
  const pwHad = pairReprUpdate(x, z0, mask, n, D, P, TRI, false, 'hadamard', w, 'p', 1e-5, 'sigmoid');
  const pwSum = pairReprUpdate(x, z0, mask, n, D, P, TRI, false, 'sum', w, 'p', 1e-5, 'silu');
  assert.notDeepEqual(Array.from(pwHad), Array.from(pwSum));

  const tw = {
    'nn.cond_factory.linear_out.weight': t([C, 4]), 'nn.init_repr_factory.linear_out.weight': t([D, 4]),
    'nn.pair_repr_builder.init_repr_factory.linear_out.weight': t([P, 4]), 'nn.pair_repr_builder.init_repr_factory.ln_out.weight': t([P], 0.1),
    'nn.pair_repr_builder.cond_factory.linear_out.weight': t([C, 2]), 'nn.pair_repr_builder.cond_factory.ln_out.weight': t([C], 0.1),
    'nn.pair_repr_builder.adaln.norm_cond.weight': t([C], 0.1),
    'nn.pair_repr_builder.adaln.to_gamma.0.weight': t([P, C]), 'nn.pair_repr_builder.adaln.to_beta.weight': t([P, C]),
    'nn.ca_linear.0.weight': t([D], 0.1), 'nn.ca_linear.1.weight': t([3, D]),
    'nn.local_latents_linear.0.weight': t([D], 0.1), 'nn.local_latents_linear.1.weight': t([lat, D]),
  };
  addCondTransitions(tw, 'nn', C);
  addTokenLayer(tw, 'nn.transformer_layers.0', { D, C, P, H });
  addTokenLayer(tw, 'nn.transformer_layers.1', { D, C, P, H });
  addPairUpdate(tw, 'nn.pair_update_layers.0', { D, P, TRI });
  const trOut = forwardTrunkCpu(n, { cond0: t([n, 4]).data, seq: t([n, 4]).data, pair: t([n * n, 4]).data, pairCond: t([2]).data }, mask, tw, {
    token_dim: D, pair_repr_dim: P, dim_cond: C, pair_cond_factory_dim: C, tri_mult_c: TRI, nheads: H, nlayers: 2,
    latent_z_dim: lat, n_residue_types: nTypes, norm_type: 'layernorm', pair_write: 'sum', tri_mult_gate: 'silu',
    update_pair_repr: true, update_pair_repr_every_n: 2,
  });
  assert.equal(trOut.bb_ca.length, n * 3); assert.equal(trOut.local_latents.length, n * lat);
  assert.equal(trOut.logits, null); assert.equal(trOut.insertion, null); assert.ok(trOut.bb_ca.every(Number.isFinite));

  const batch = {
    padding_mask: new Uint8Array([1, 1]), is_in_context_conditioning: new Uint8Array([0, 0]),
    supports_local_latent: new Uint8Array([1, 1]), token_type: new Int32Array([0, 0]),
    atom37_mask: new Uint8Array(n * 37).fill(1), coords_nm: t([n * 37 * 3]).data,
  };
  for (const withPair of [false, true]) {
    const ew = {
      'autoencoder.encoder.init_repr_factory.linear_out.weight': t([D, 148]),
      'autoencoder.encoder.latent_decoder_mean_n_log_scale.0.weight': t([D], 0.1),
      'autoencoder.encoder.latent_decoder_mean_n_log_scale.1.weight': t([2 * lat, D]),
    };
    addCondTransitions(ew, 'autoencoder.encoder', C);
    addTokenLayer(ew, 'autoencoder.encoder.transformer_layers.0', { D, C, P: withPair ? P : 0, H });
    if (withPair) {
      addPairUpdate(ew, 'autoencoder.encoder.pair_update_layers.0', { D, P, TRI });
      ew['autoencoder.encoder.pair_to_single.0.linear.weight'] = t([D, P]);
    }
    const enc = encodeLatentsCpu(batch, {
      n, weights: ew, deterministic: true,
      pairFeats: withPair ? new Float32Array(n * n * P) : null,
      cfg: { token_dim: D, dim_cond: C, nheads: H, nlayers: 1, latent_z_dim: lat, pair_repr_dim: withPair ? P : 0, tri_mult_c: TRI, feats_seq: ['x1_a37coors_nm'] },
    });
    assert.equal(enc.zLatent.length, n * lat); assert.ok(enc.zLatent.every(Number.isFinite));

    const dw = {
      'autoencoder.decoder.init_repr_factory.linear_out.weight': t([D, 3 + lat]),
      'autoencoder.decoder.logit_linear.0.weight': t([D], 0.1), 'autoencoder.decoder.logit_linear.1.weight': t([nTypes, D]),
      'autoencoder.decoder.struct_linear.0.weight': t([D], 0.1), 'autoencoder.decoder.struct_linear.1.weight': t([111, D]),
      'autoencoder.decoder.atom_presence_linear.0.weight': t([D], 0.1), 'autoencoder.decoder.atom_presence_linear.1.weight': t([37, D]),
    };
    addCondTransitions(dw, 'autoencoder.decoder', C);
    addTokenLayer(dw, 'autoencoder.decoder.transformer_layers.0', { D, C, P: withPair ? P : 0, H });
    if (withPair) addPairUpdate(dw, 'autoencoder.decoder.pair_update_layers.0', { D, P, TRI });
    const dec = decodeLatentsCpu(batch, {
      n, caNm: new Float32Array(n * 3), z: enc.zLatent, seq: new Int32Array([0, 0]), weights: dw,
      pairFeats: withPair ? new Float32Array(n * n * P) : null,
      cfg: { token_dim: D, dim_cond: C, nheads: H, nlayers: 1, latent_z_dim: lat, n_residue_types: nTypes, pair_repr_dim: withPair ? P : 0, tri_mult_c: TRI, feats_seq: ['ca_coors_nm', 'z_latent_seq'] },
    });
    assert.equal(dec.residueType.length, n); assert.ok(dec.coorsNm.every(Number.isFinite));
  }
});

test('hardening regressions: flow, safetensors, features, yaml/cif, output, encoderSeqFeatures', async () => {
  assert.equal(tsrRatio(1.0, 1.0, 1.0), 1);
  assert.equal(scheduleTsrSafe({ mode: 'log', p: 2.0 }, 0).length, 0);
  const g = noiseSchedule(new Float64Array([0.5, 1.0, 1.0]), { mode: 'tan', p: 1, clamp_val: 10 }, { sampling_mode: 'vf_tsr', tsr_k: 1, tsr_sigma: 1 });
  assert.ok(Array.from(g).every(Number.isFinite));

  const badHdr = new ArrayBuffer(16); new DataView(badHdr).setBigUint64(0, 999999n, true);
  assert.throws(() => parseSafetensors(badHdr), /Invalid safetensors header length/);
  const oobHdr = new TextEncoder().encode(JSON.stringify({ x: { dtype: 'F32', shape: [4], data_offsets: [0, 999] } }));
  const oobBuf = new ArrayBuffer(8 + oobHdr.byteLength + 16);
  new DataView(oobBuf).setBigUint64(0, BigInt(oobHdr.byteLength), true);
  new Uint8Array(oobBuf, 8, oobHdr.byteLength).set(oobHdr);
  assert.throws(() => parseSafetensors(oobBuf), /out of bounds/);

  const origFetch = globalThis.fetch;
  try {
    const validHdr = new TextEncoder().encode(JSON.stringify({ a: { dtype: 'F32', shape: [1], data_offsets: [0, 4] } }));
    const valid = new Uint8Array(8 + validHdr.byteLength + 4);
    new DataView(valid.buffer).setBigUint64(0, BigInt(validHdr.byteLength), true);
    valid.set(validHdr, 8); new DataView(valid.buffer).setFloat32(8 + validHdr.byteLength, 3.5, true);
    globalThis.fetch = async () => new Response(new ReadableStream({
      start(c) { c.enqueue(valid.slice(0, 10)); c.enqueue(valid.slice(10)); c.close(); },
    }), { status: 200, headers: { 'content-length': '4' } });
    assert.equal((await fetchSafetensors('https://example.invalid/ok.safetensors', { useCache: false, onProgress: () => {} })).tensors.a.data[0], 3.5);

    let encCalls = 0;
    globalThis.fetch = async (u) => {
      const s = String(u);
      if (s.endsWith('manifest.json')) return new Response(JSON.stringify({ version: 1, bundle: { format: 'f16', bytes: 16 }, shards: [{ file: 'c.bin', bytes: 8, role: 'core' }, { file: 'e.bin', bytes: 8, role: 'encoder' }], tensors: {} }));
      if (s.endsWith('config.json')) return new Response(JSON.stringify({ nn: {} }));
      if (s.endsWith('e.bin')) { encCalls += 1; await new Promise((r) => setTimeout(r, 10)); }
      return new Response(new Uint8Array(8));
    };
    const sh = await fetchShardedWeights('https://example.invalid/w', { useCache: false });
    await Promise.all([sh.loadEncoder(), sh.loadEncoder()]);
    assert.equal(encCalls, 1);
  } finally { globalThis.fetch = origFetch; }

  const b = {
    padding_mask: new Uint8Array([1]), token_type: new Int32Array([3]), atom37_mask: new Uint8Array(37).fill(1),
    atom_mask: new Uint8Array(37).fill(1), chiral_frame_atoms: new Int32Array(12), chiral_frame_mask: new Uint8Array(3),
    condition_coordinate_1_atom: new Float32Array(37 * 3), charge: new Float32Array(37).fill(NaN), element: new Float32Array(37).fill(NaN),
  };
  b.condition_coordinate_1_atom[0] = Infinity; b.condition_coordinate_1_atom[1] = 1; b.condition_coordinate_1_atom[2] = 2;
  const fRes = trunkSeqFeatures(b, {
    n: 1, xt: { bb_ca: new Float32Array(3), local_latents: new Float32Array(32) },
    feats: ['chirality', 'cond_a37coors_nm', 'atom_charge', 'atomic_element'],
    weights: { 'nn.init_repr_factory.feat_creators.2.embedding.weight': t([11, 16], 0.1), 'nn.init_repr_factory.feat_creators.3.embedding.weight': t([128, 16], 0.1) },
  });
  assert.ok(fRes.data.every(Number.isFinite));
  const eRes = encoderSeqFeatures({ padding_mask: new Uint8Array([1]), token_type: new Int32Array([0]), atom37_mask: new Uint8Array(37).fill(1) }, { n: 1, feats: ['atom_coors'], weights: {} });
  assert.equal(eRes.dim, 148); assert.ok(eRes.data.every((v) => v === 0));

  assert.equal(parseConditionSpecYaml('note: "hello \\"world # keep"\n').note, 'hello "world # keep');
  const nums = parseConditionSpecYaml('a: 1e-5\nb: .5\nc: "\n');
  assert.equal(nums.a, 1e-5); assert.equal(nums.b, 0.5); assert.equal(nums.c, '"');
  assert.deepEqual(parseCifBlock('data_first\n_entry.id FIRST\ndata_second\n_entry.id SECOND\n').entry.id, ['FIRST']);
  assert.ok(parseCifBlock('data_t\n_entry.id T\n;unclosed\n_atom_site.id 1\n').atom_site);

  const validAtoms = [
    { atomName: 'CA', resName: 'ALA', chainId: 'A1', resId: 10000, insCode: '', element: 'C', x: -123.456, y: 2, z: 3, bFactor: 0, occupancy: 1 },
    { atomName: 'CA', resName: 'GLY', chainId: 'A2', resId: 1, insCode: '', element: 'C', x: 9999.999, y: -999.999, z: 0, bFactor: 0, occupancy: 1 },
  ];
  const pdb = toPdbString(validAtoms);
  for (const line of pdb.split('\n').filter((l) => l.startsWith('ATOM'))) assert.ok(line.length <= 80);

  const largeAtoms = [
    { atomName: 'CA', resName: 'ALA', chainId: 'A', resId: 1, insCode: '', element: 'C', x: -12345.678, y: 123456.789, z: 3, bFactor: 0, occupancy: 1 },
  ];
  assert.throws(() => toPdbString(largeAtoms), /exceeds fixed-width PDB range.*mmCIF/i);
  assert.throws(
    () => toPdbString([{ ...largeAtoms[0], x: 10000.0, y: 0 }]),
    /exceeds fixed-width PDB range.*mmCIF/i,
  );
  const largeCif = toCifString(largeAtoms);
  assert.ok(largeCif.includes('-12345.678') && largeCif.includes('123456.789'));

  for (const bad of [NaN, Infinity, -Infinity]) {
    const badAtoms = [{ ...validAtoms[0], x: bad }];
    assert.throws(() => toPdbString(badAtoms), /Invalid PDB.*finite/);
    assert.throws(() => toCifString(badAtoms), /Invalid mmCIF.*finite/);
  }
});

function makeMockGpuDevice({ subgroups = true, f16 = false, maxComputeWorkgroupStorageSize = 32768 } = {}) {
  const shaders = new Map();
  const buffers = [];
  const bindGroups = [];
  const written = new Map();
  const features = new Set();
  if (subgroups) features.add('subgroups');
  if (f16) features.add('shader-f16');
  const device = {
    features,
    adapterInfo: subgroups ? { subgroupMinSize: 32, subgroupMaxSize: 32 } : {},
    limits: {
      maxStorageBufferBindingSize: 2 * 1024 * 1024 * 1024,
      minStorageBufferOffsetAlignment: 256,
      maxComputeWorkgroupStorageSize,
    },
    shaders,
    buffers,
    bindGroups,
    written,
    createBuffer(desc) {
      const buf = {
        ...desc,
        _bytes: new Uint8Array(desc.size),
        destroy() {},
        async mapAsync() {},
        getMappedRange(offset = 0, size = desc.size - offset) {
          return buf._bytes.buffer.slice(offset, offset + size);
        },
        unmap() {},
      };
      buffers.push(buf);
      return buf;
    },
    createShaderModule({ label, code }) {
      shaders.set(label, code);
      return { label, code };
    },
    async createComputePipelineAsync({ label, compute }) {
      return {
        label,
        shader: compute.module,
        getBindGroupLayout() { return {}; },
      };
    },
    createBindGroup(desc) {
      const bg = { ...desc };
      bindGroups.push(bg);
      return bg;
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          dst._bytes.set(src._bytes.subarray(srcOff, srcOff + size), dstOff);
        },
        finish() { return {}; },
      };
    },
    queue: {
      writeBuffer(buf, offset, data, dataOffset = 0, size = undefined) {
        const src = data instanceof ArrayBuffer
          ? new Uint8Array(data, dataOffset, size ?? (data.byteLength - dataOffset))
          : new Uint8Array(data.buffer, data.byteOffset + dataOffset, size ?? (data.byteLength - dataOffset));
        buf._bytes.set(src, offset);
        written.set(buf, new Uint8Array(buf._bytes));
      },
      submit() {},
      async onSubmittedWorkDone() {},
    },
  };
  return device;
}

function makeFullTrunkWeights({
  nlayers = 2,
  latentDim = 6,
  nTypes = 21,
  hasPairUpdate = [true, false],
  hasPairToSingle = null,
  withSeqHead = true,
  withRecycling = true,
  withBiases = false,
  condIn = 64,
  seqIn = 40,
  pairIn = 40,
  pairCondIn = 16,
} = {}) {
  const D = 768; const P = 384; const C = 256; const H = 12; const TRI = 256;
  const zero = (shape) => ({ data: new Float32Array(shape.reduce((a, b) => a * b, 1)), shape });
  const ones = (shape) => {
    const data = new Float32Array(shape.reduce((a, b) => a * b, 1));
    data.fill(0.01);
    return { data, shape };
  };
  const w = {
    'nn.cond_factory.linear_out.weight': zero([C, condIn]),
    'nn.init_repr_factory.linear_out.weight': zero([D, seqIn]),
    'nn.pair_repr_builder.init_repr_factory.linear_out.weight': zero([P, pairIn]),
    'nn.pair_repr_builder.init_repr_factory.ln_out.weight': ones([P]),
    'nn.pair_repr_builder.cond_factory.linear_out.weight': zero([C, pairCondIn]),
    'nn.pair_repr_builder.cond_factory.ln_out.weight': ones([C]),
    'nn.pair_repr_builder.adaln.norm_cond.weight': ones([C]),
    'nn.pair_repr_builder.adaln.to_gamma.0.weight': zero([P, C]),
    'nn.pair_repr_builder.adaln.to_gamma.0.bias': zero([P]),
    'nn.pair_repr_builder.adaln.to_beta.weight': zero([P, C]),
    'nn.ca_linear.0.weight': ones([D]),
    'nn.ca_linear.1.weight': zero([3, D]),
    'nn.local_latents_linear.0.weight': ones([D]),
    'nn.local_latents_linear.1.weight': zero([latentDim, D]),
  };
  if (withBiases) {
    w['nn.pair_repr_builder.init_repr_factory.ln_out.bias'] = ones([P]);
    w['nn.pair_repr_builder.cond_factory.ln_out.bias'] = ones([C]);
    w['nn.pair_repr_builder.adaln.norm_cond.bias'] = ones([C]);
    w['nn.pair_repr_builder.adaln.to_beta.bias'] = ones([P]);
    w['nn.ca_linear.0.bias'] = ones([D]);
    w['nn.ca_linear.1.bias'] = ones([3]);
    w['nn.local_latents_linear.0.bias'] = ones([D]);
    w['nn.local_latents_linear.1.bias'] = ones([latentDim]);
  }
  if (withSeqHead) {
    w['nn.sequence_readout.0.weight'] = ones([D]);
    w['nn.sequence_readout.1.weight'] = zero([nTypes, D]);
    if (withBiases) {
      w['nn.sequence_readout.0.bias'] = ones([D]);
      w['nn.sequence_readout.1.bias'] = ones([nTypes]);
    }
  }
  if (withRecycling) {
    w['nn.s_cycle_norm.weight'] = ones([D]);
    w['nn.s_cycle_proj.weight'] = zero([D, D]);
    w['nn.z_cycle_norm.weight'] = ones([P]);
    w['nn.z_cycle_proj.weight'] = zero([P, P]);
    if (withBiases) {
      w['nn.s_cycle_norm.bias'] = ones([D]);
      w['nn.z_cycle_norm.bias'] = ones([P]);
    }
  }
  for (const k of [1, 2]) {
    w[`nn.transition_c_${k}.swish_linear.0.weight`] = zero([4 * C, C]);
    w[`nn.transition_c_${k}.linear_out.weight`] = zero([C, 2 * C]);
  }
  for (let i = 0; i < nlayers; i += 1) {
    const p = `nn.transformer_layers.${i}`;
    for (const q of ['mhba.adaln', 'transition.adaln']) {
      w[`${p}.${q}.norm_cond.weight`] = ones([C]);
      w[`${p}.${q}.to_gamma.0.weight`] = zero([D, C]);
      w[`${p}.${q}.to_gamma.0.bias`] = zero([D]);
      w[`${p}.${q}.to_beta.weight`] = zero([D, C]);
      if (withBiases) {
        w[`${p}.${q}.norm_cond.bias`] = ones([C]);
        w[`${p}.${q}.to_beta.bias`] = ones([D]);
      }
    }
    w[`${p}.mhba.mha.node_norm.weight`] = ones([D]);
    w[`${p}.mhba.mha.to_qkv.weight`] = zero([3 * D, D]);
    w[`${p}.mhba.mha.to_g.weight`] = zero([D, D]);
    w[`${p}.mhba.mha.q_layer_norm.weight`] = ones([D]);
    w[`${p}.mhba.mha.k_layer_norm.weight`] = ones([D]);
    w[`${p}.mhba.mha.to_out_node.weight`] = zero([D, D]);
    w[`${p}.mhba.scale_output.to_adaln_zero_gamma.0.weight`] = zero([D, C]);
    w[`${p}.mhba.scale_output.to_adaln_zero_gamma.0.bias`] = zero([D]);
    w[`${p}.transition.scale_output.to_adaln_zero_gamma.0.weight`] = zero([D, C]);
    w[`${p}.transition.scale_output.to_adaln_zero_gamma.0.bias`] = zero([D]);
    w[`${p}.transition.transition.swish_linear.0.weight`] = zero([8 * D, D]);
    w[`${p}.transition.transition.linear_out.weight`] = zero([D, 4 * D]);
    const hasP2S = hasPairToSingle ? hasPairToSingle[i] : true;
    if (hasP2S) {
      w[`${p}.mhba.mha.pair_norm.weight`] = ones([P]);
      w[`${p}.mhba.mha.to_bias.weight`] = zero([H, P]);
      if (withBiases) {
        w[`${p}.mhba.mha.pair_norm.bias`] = ones([P]);
        w[`${p}.mhba.mha.to_bias.bias`] = ones([H]);
      }
    }
    if (hasPairUpdate[i]) {
      const q = `nn.pair_update_layers.${i}`;
      w[`${q}.layer_norm_in.weight`] = ones([D]);
      w[`${q}.layer_norm_in.bias`] = zero([D]);
      w[`${q}.linear_x.weight`] = zero([2 * P, D]);
      for (const d of ['tri_mult_out', 'tri_mult_in']) {
        w[`${q}.${d}.layer_norm_in.weight`] = ones([P]);
        w[`${q}.${d}.layer_norm_out.weight`] = ones([TRI]);
        for (const s of ['a_p', 'a_g', 'b_p', 'b_g']) w[`${q}.${d}.linear_${s}.weight`] = zero([TRI, P]);
        w[`${q}.${d}.linear_z.weight`] = zero([P, TRI]);
        w[`${q}.${d}.linear_g.weight`] = zero([P, P]);
      }
      w[`${q}.transition_out.layer_norm.weight`] = ones([P]);
      w[`${q}.transition_out.layer_norm.bias`] = zero([P]);
      w[`${q}.transition_out.linear_1.weight`] = zero([2 * P, P]);
      w[`${q}.transition_out.linear_1.bias`] = zero([2 * P]);
      w[`${q}.transition_out.linear_2.weight`] = zero([P, 2 * P]);
      w[`${q}.transition_out.linear_2.bias`] = zero([P]);
    }
  }
  return w;
}

function makeMockGLContext() {
  const calls = [];
  const mkTensor = (size, half = false, data = null) => ({
    size,
    half,
    data: data ? Float32Array.from(data) : new Float32Array(size),
    freed: false,
    free() { this.freed = true; },
  });
  return {
    calls,
    upload(data, opts = {}) {
      calls.push({ op: 'upload', size: data.length, opts });
      return mkTensor(data.length, opts.half ?? false, data);
    },
    tensor(size, half = false) {
      return mkTensor(size, half);
    },
    kernel(name, glsl, out, opts = {}) {
      calls.push({ op: 'kernel', name, glsl, out, inputs: opts.inputs ?? {}, ints: opts.ints ?? {}, floats: opts.floats ?? {} });
      return out;
    },
    elementwise(name, expr, size, opts = {}) {
      const out = mkTensor(size, opts.half ?? false);
      calls.push({ op: 'elementwise', name, expr, size, pre: opts.pre ?? '', out, inputs: opts.inputs ?? {}, ints: opts.ints ?? {}, floats: opts.floats ?? {} });
      return out;
    },
    read(t) { return Float32Array.from(t.data); },
    async readAsync(t) { return Float32Array.from(t.data); },
    async idle() {},
    destroy() {},
  };
}

test('Finding 1 & 2: non-32 latentDim, non-147 nResidueTypes, and optional sequenceReadout across shared, CPU, and WebGPU', async () => {
  const n = 3; const lat = 6; const nTypes = 21;
  const cfg = { nn: { latent_z_dim: lat, n_residue_types: nTypes } };
  const emit = { bb_ca: new Uint8Array([1, 1, 1]), local_latents: new Uint8Array([1, 1, 1]) };
  const rng = seededRng(42);
  const xt0 = sampleInitialNoise({
    n, emit, coordCondMask: new Uint8Array(n), moleculeIid: new Int32Array([0, 0, 0]), rng, latentDim: lat,
  });
  assert.equal(xt0.bb_ca.length, n * 3);
  assert.equal(xt0.local_latents.length, n * lat);
  const steppedLl = simulationStep({
    x: xt0.local_latents, v: new Float32Array(n * lat).fill(0.1), t: 0.2, dt: 0.1, gt: 0.0,
    emit: emit.local_latents, dim: lat, step: { sampling_mode: 'vf', sc_scale_noise: 0 }, rng,
  });
  assert.equal(steppedLl.length, n * lat);

  const corrupted = corruptBatch({
    n,
    x1: { bb_ca: new Float32Array(n * 3), local_latents: new Float32Array(n * lat).fill(1.25) },
    partialTDict: { bb_ca: 0.4, local_latents: 0.4 },
    emit,
    coordCondMask: new Uint8Array(n),
    moleculeIid: new Int32Array([0, 0, 0]),
    rng,
    latentDim: lat,
  });
  assert.equal(corrupted.x0.local_latents.length, n * lat);
  assert.equal(corrupted.xt.local_latents.length, n * lat);

  const batch = {
    padding_mask: new Uint8Array([1, 1, 1]),
    token_type: new Int32Array([0, 0, 0]),
    condition_sequence_1_residue: new Int32Array([0, 0, 2]),
    is_in_context_conditioning: new Uint8Array([0, 0, 0]),
    supports_local_latent: new Uint8Array([1, 1, 1]),
    atom37_mask: new Uint8Array(n * 37).fill(1),
  };
  const feat = trunkSeqFeatures(batch, { n, xt: xt0, feats: ['xt_bb_ca', 'xt_local_latents'], weights: {}, latentDim: lat });
  assert.equal(feat.dim, 3 + lat);
  assert.throws(
    () => trunkSeqFeatures(batch, { n, xt: { bb_ca: new Float32Array(n * 3), local_latents: new Float32Array(n * 32) }, feats: ['xt_bb_ca', 'xt_local_latents'], weights: {}, latentDim: lat }),
    /expected/,
  );

  // Absent optional sequenceReadout (`seqLogits == null`) must not dereference null.
  const seqNoHead = sequenceForDecoder(batch, n, null, nTypes);
  assert.deepEqual(Array.from(seqNoHead), [0, 0, 2]);
  const logits21 = new Float32Array(n * nTypes);
  logits21[0 * nTypes + 19] = 5;
  logits21[1 * nTypes + 4] = 5;
  logits21[2 * nTypes + 11] = 5;
  const seqWithHead = sequenceForDecoder(batch, n, logits21, nTypes);
  assert.deepEqual(Array.from(seqWithHead), [19, 4, 2]);

  // WebGPU trunk parameterized latentDim = 6 and latentDim = 40 (> 32 tiling).
  for (const testLat of [6, 40]) {
    const dev = makeMockGpuDevice({ subgroups: true, f16: false });
    const w = makeFullTrunkWeights({ nlayers: 2, latentDim: testLat, nTypes, hasPairUpdate: [true, false] });
    const trunk = new Rfd4pTrunkGpu(dev, w, {
      token_dim: 768, pair_repr_dim: 384, dim_cond: 256, nheads: 12, nlayers: 2, tri_mult_c: 256,
      latent_z_dim: testLat, n_residue_types: nTypes,
    });
    const dims = { seq: 40, cond: 64, pair: 40, pairCond: 16 };
    await trunk.record(n, dims, true);
    const headStep = trunk.headFastProgram.steps[0];
    assert.equal(headStep.label, 'headFast');
    const headWgsl = headStep.pipeline.shader.code;
    assert.match(headWgsl, new RegExp(`for \\(var c0 = 0u; c0 < ${testLat}u; c0 \\+= 32u\\)`));
    assert.match(headWgsl, new RegExp(`\\(rBase \\+ 0u\\) \\* ${testLat}u \\+ col`));
    assert.match(headWgsl, /var<workgroup> outTile: array<f32, 512>;/);

    const simStep = trunk.simStepProgram.steps[0];
    const simWgsl = simStep.pipeline.shader.code;
    assert.match(simWgsl, /let latDim = U\(2u\);/);
    assert.match(simWgsl, /let outDim = U\(3u\);/);
    assert.doesNotMatch(simWgsl, /\b32u\b/);
    const simU = new Uint32Array(dev.written.get(simStep.bindGroup.entries[0].resource.buffer).buffer);
    assert.equal(simU[0], n * (3 + testLat));
    assert.equal(simU[4], n);
    assert.equal(simU[6], testLat);
    assert.equal(simU[7], 3 + testLat + nTypes);

    assert.equal(trunk.buf.out.floats, n * (3 + testLat + nTypes + 3 + testLat));
    const res = await trunk.forward(n, {
      seq: new Float32Array(n * 40),
      cond0: new Float32Array(n * 64),
      cond1: new Float32Array(n * 64),
      pair: new Float32Array(n * n * 40),
      pairCond: new Float32Array(16),
    }, 1, { simBuf: new Float32Array(16 + n * (3 + testLat)) });
    assert.equal(res.bb_ca.length, n * 3);
    assert.equal(res.local_latents.length, n * testLat);
    assert.equal(res.logits.length, n * nTypes);
    assert.equal(res.x1.local_latents.length, n * testLat);
  }
});

test('Finding 3 & 4: WebGPU exact layernorm paths and generalized pair-update schedules (activeZIsInit & fuseFinalZc)', async () => {
  // Finding 3: layernorm with biases must bypass all RMS-only fused kernels.
  const devLn = makeMockGpuDevice({ subgroups: true, f16: false });
  const wLn = makeFullTrunkWeights({ nlayers: 2, latentDim: 6, nTypes: 21, hasPairUpdate: [false, false], withBiases: true });
  const trunkLn = new Rfd4pTrunkGpu(devLn, wLn, {
    token_dim: 768, pair_repr_dim: 384, dim_cond: 256, nheads: 12, nlayers: 2, tri_mult_c: 256,
    latent_z_dim: 6, n_residue_types: 21, norm_type: 'layernorm', update_pair_repr: false,
  });
  await trunkLn.record(4, { seq: 40, cond: 64, pair: 40, pairCond: 16 }, true);
  assert.ok(trunkLn.initProgram.steps.some((s) => s.label.startsWith('zInitBinAdd')));
  assert.ok(!trunkLn.initProgram.steps.some((s) => s.label === 'pairToBias'));
  const firstPassLn = trunkLn.passPrograms[3].flatMap((p) => p.steps);
  assert.ok(firstPassLn.some((s) => s.label === 'add-s-cyc-bias'));
  assert.ok(firstPassLn.some((s) => s.label.startsWith('add-z-cyc-bias')));
  assert.ok(firstPassLn.some((s) => s.label === 'pairToBias-ln'));
  assert.ok(!firstPassLn.some((s) => s.label === 'pairToBias'));
  assert.ok(!trunkLn.headFastProgram.steps.some((s) => s.label === 'headFast'));
  assert.ok(trunkLn.headFastProgram.steps.filter((s) => s.label.startsWith('ln ')).length >= 2);

  // Finding 4A: no pair update at layer 0, pair update at layer 1 (`[false, true, false]`).
  // Layer 1 must read B.zInit (not uninitialized B.z); layer 2 must read B.z (updated by layer 1).
  const dev4a = makeMockGpuDevice({ subgroups: true, f16: false });
  const w4a = makeFullTrunkWeights({ nlayers: 3, latentDim: 6, nTypes: 21, hasPairUpdate: [false, true, false] });
  const trunk4a = new Rfd4pTrunkGpu(dev4a, w4a, {
    token_dim: 768, pair_repr_dim: 384, dim_cond: 256, nheads: 12, nlayers: 3, tri_mult_c: 256,
    latent_z_dim: 6, n_residue_types: 21, update_pair_repr: true,
  });
  await trunk4a.record(4, { seq: 40, cond: 64, pair: 40, pairCond: 16 }, true);
  const p2bSteps4a = trunk4a.passPrograms[0].flatMap((p) => p.steps).filter((s) => s.label === 'pairToBias');
  assert.equal(p2bSteps4a.length, 2); // layer 0 reused initProgram bias; layer 1 & layer 2 run pairToBias
  assert.equal(p2bSteps4a[0].bindGroup.entries[1].resource.buffer, trunk4a.buf.zInit);
  assert.equal(p2bSteps4a[1].bindGroup.entries[1].resource.buffer, trunk4a.buf.z);

  // Finding 4B: pair update on final layer (`[false, true]`) with recycling must NOT fuse stale zc before pair update,
  // and must compute B.zc from updated B.z after the final pair update.
  const dev4b = makeMockGpuDevice({ subgroups: true, f16: false });
  const w4b = makeFullTrunkWeights({ nlayers: 2, latentDim: 6, nTypes: 21, hasPairUpdate: [false, true] });
  const trunk4b = new Rfd4pTrunkGpu(dev4b, w4b, {
    token_dim: 768, pair_repr_dim: 384, dim_cond: 256, nheads: 12, nlayers: 2, tri_mult_c: 256,
    latent_z_dim: 6, n_residue_types: 21, update_pair_repr: true,
  });
  await trunk4b.record(4, { seq: 40, cond: 64, pair: 40, pairCond: 16 }, true);
  const cycle0Next4b = trunk4b.passPrograms[3].flatMap((p) => p.steps);
  const lastNormZc4b = cycle0Next4b.filter((s) => s.label.startsWith('rms ') && s.bindGroup.entries[2]?.resource.buffer === trunk4b.buf.zc);
  assert.equal(lastNormZc4b.length, 1);
  assert.equal(lastNormZc4b[0].bindGroup.entries[1].resource.buffer, trunk4b.buf.z);

  // Finding 4C: final layer uses `bias2` (dual bias from layer 1) with recycling -> must explicitly compute B.zc.
  const dev4c = makeMockGpuDevice({ subgroups: true, f16: false });
  const w4c = makeFullTrunkWeights({ nlayers: 3, latentDim: 6, nTypes: 21, hasPairUpdate: [true, false, false] });
  const trunk4c = new Rfd4pTrunkGpu(dev4c, w4c, {
    token_dim: 768, pair_repr_dim: 384, dim_cond: 256, nheads: 12, nlayers: 3, tri_mult_c: 256,
    latent_z_dim: 6, n_residue_types: 21, update_pair_repr: true,
  });
  assert.equal(trunk4c.w.layers[2].usesBias2, true);
  await trunk4c.record(4, { seq: 40, cond: 64, pair: 40, pairCond: 16 }, true);
  const cycle0Next4c = trunk4c.passPrograms[3].flatMap((p) => p.steps);
  const lastNormZc4c = cycle0Next4c.filter((s) => s.label.startsWith('rms ') && s.bindGroup.entries[2]?.resource.buffer === trunk4c.buf.zc);
  assert.equal(lastNormZc4c.length, 1);
  assert.equal(lastNormZc4c[0].bindGroup.entries[1].resource.buffer, trunk4c.buf.z);

  // Finding 4D: no pair updates at all (`[false, false]`) with recycling -> B.zc must read B.zInit, never uninitialized B.z.
  const dev4d = makeMockGpuDevice({ subgroups: true, f16: false });
  const w4d = makeFullTrunkWeights({ nlayers: 2, latentDim: 6, nTypes: 21, hasPairUpdate: [false, false] });
  const trunk4d = new Rfd4pTrunkGpu(dev4d, w4d, {
    token_dim: 768, pair_repr_dim: 384, dim_cond: 256, nheads: 12, nlayers: 2, tri_mult_c: 256,
    latent_z_dim: 6, n_residue_types: 21, update_pair_repr: false,
  });
  await trunk4d.record(4, { seq: 40, cond: 64, pair: 40, pairCond: 16 }, true);
  const cycle0Next4d = trunk4d.passPrograms[3].flatMap((p) => p.steps);
  const p2bFinal4d = cycle0Next4d.filter((s) => s.label === 'pairToBias');
  assert.equal(p2bFinal4d.length, 1);
  assert.equal(p2bFinal4d[0].bindGroup.entries[1].resource.buffer, trunk4d.buf.zInit);
  assert.ok(p2bFinal4d[0].pipeline.label.includes('-zc'), 'final layer fuses zc directly from active B.zInit');
});

test('Finding 3, 5, 8: WebGL layernorm fallback, non-4-multiple _pairWrite, AE pairFeats + _pairToSingle, P=0 skip, contiguous _pairBias', async () => {
  const n = 2; const D = 8; const C = 4; const H = 2; const TRI = 4; const lat = 6; const nTypes = 20;

  // Finding 8A: P === 0 trunk with zero pair weights must succeed without touching nn.pair_repr_builder.*.
  {
    const ctx = makeMockGLContext();
    const w0 = {
      'nn.cond_factory.linear_out.weight': t([C, 4]),
      'nn.init_repr_factory.linear_out.weight': t([D, 4]),
      'nn.ca_linear.0.weight': t([D], 0.1), 'nn.ca_linear.1.weight': t([3, D]),
      'nn.local_latents_linear.0.weight': t([D], 0.1), 'nn.local_latents_linear.1.weight': t([lat, D]),
    };
    addCondTransitions(w0, 'nn', C);
    addTokenLayer(w0, 'nn.transformer_layers.0', { D, C, P: 0, H });
    const gl = new Rfd4pModelGL(w0, { ctx });
    const out = await gl.forwardTrunk(
      n,
      { cond0: t([n, 4]).data, seq: t([n, 4]).data },
      new Uint8Array([1, 1]),
      { token_dim: D, pair_repr_dim: 0, dim_cond: C, nheads: H, nlayers: 1, latent_z_dim: lat, n_residue_types: nTypes },
      1,
    );
    assert.equal(out.bb_ca.length, n * 3);
    assert.equal(out.local_latents.length, n * lat);
    assert.equal(out.logits, null);
    assert.ok(!ctx.calls.some((c) => c.name?.startsWith('pairbias')));
  }

  // Finding 8B & 3: contiguous _pairBias batching skips layers without to_bias, and layernorm bypasses RMS-only _pairBias.
  for (const normType of ['rmsnorm', 'layernorm']) {
    const P = 8;
    const ctx = makeMockGLContext();
    const w = {
      'nn.cond_factory.linear_out.weight': t([C, 4]),
      'nn.init_repr_factory.linear_out.weight': t([D, 4]),
      'nn.pair_repr_builder.init_repr_factory.linear_out.weight': t([P, 4]),
      'nn.pair_repr_builder.init_repr_factory.ln_out.weight': t([P], 0.1),
      'nn.pair_repr_builder.cond_factory.linear_out.weight': t([C, 2]),
      'nn.pair_repr_builder.cond_factory.ln_out.weight': t([C], 0.1),
      'nn.pair_repr_builder.adaln.norm_cond.weight': t([C], 0.1),
      'nn.pair_repr_builder.adaln.to_gamma.0.weight': t([P, C]),
      'nn.pair_repr_builder.adaln.to_gamma.0.bias': t([P], 0.01),
      'nn.pair_repr_builder.adaln.to_beta.weight': t([P, C]),
      'nn.ca_linear.0.weight': t([D], 0.1), 'nn.ca_linear.1.weight': t([3, D]),
      'nn.local_latents_linear.0.weight': t([D], 0.1), 'nn.local_latents_linear.1.weight': t([lat, D]),
    };
    addCondTransitions(w, 'nn', C);
    // Layers 0, 2, 3 have pair bias; layer 1 does NOT.
    addTokenLayer(w, 'nn.transformer_layers.0', { D, C, P, H });
    addTokenLayer(w, 'nn.transformer_layers.1', { D, C, P: 0, H });
    addTokenLayer(w, 'nn.transformer_layers.2', { D, C, P, H });
    addTokenLayer(w, 'nn.transformer_layers.3', { D, C, P, H });
    if (normType === 'layernorm') {
      w['nn.transformer_layers.0.mhba.mha.pair_norm.bias'] = t([P], 0.02);
      w['nn.transformer_layers.0.mhba.mha.to_bias.bias'] = t([H], 0.02);
    }
    const gl = new Rfd4pModelGL(w, { ctx });
    const pbBatches = [];
    const origPB = gl._pairBias.bind(gl);
    gl._pairBias = (z, rows, pDim, hDim, layers, pref) => {
      pbBatches.push([...layers]);
      return origPB(z, rows, pDim, hDim, layers, pref);
    };
    await gl.forwardTrunk(
      n,
      { cond0: t([n, 4]).data, seq: t([n, 4]).data, pair: t([n * n, 4]).data, pairCond: t([2]).data },
      new Uint8Array([1, 1]),
      { token_dim: D, pair_repr_dim: P, dim_cond: C, pair_cond_factory_dim: C, nheads: H, nlayers: 4, latent_z_dim: lat, norm_type: normType, update_pair_repr: false },
      1,
    );
    if (normType === 'rmsnorm') {
      assert.deepEqual(pbBatches, [[0], [2, 3]]);
    } else {
      assert.deepEqual(pbBatches, []);
      assert.ok(ctx.calls.some((c) => c.name === 'normstats-ln-v' || c.name === 'normstats1-ln'));
    }
  }

  // Finding 5A: _pairWrite with P % 4 !== 0 (P = 6) uses scalar pairwrite1 instead of vec4 pairwrite4.
  {
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL({}, { ctx });
    const z = ctx.tensor(n * n * 6);
    const pij = ctx.tensor(n * 2 * 6);
    const pm = ctx.tensor(n * n);
    gl._pairWrite({ n, P: 6, z, pij, pm, pairWrite: 'sum' });
    assert.ok(ctx.calls.some((c) => c.op === 'elementwise' && c.name === 'pairwrite1-sum'));
    assert.ok(!ctx.calls.some((c) => c.name === 'pairwrite4-sum'));
  }

  // Finding 5B: WebGL AE encode/decode accepts pairFeats, projects or uploads them, runs _pairToSingle, and rejects bad length.
  {
    const P = 6; // non-multiple of 4 as well!
    const batch = {
      padding_mask: new Uint8Array([1, 1]), is_in_context_conditioning: new Uint8Array([0, 0]),
      supports_local_latent: new Uint8Array([1, 1]), token_type: new Int32Array([0, 0]),
      atom37_mask: new Uint8Array(n * 37).fill(1), coords_nm: t([n * 37 * 3]).data,
    };
    const dw = {
      'autoencoder.decoder.init_repr_factory.linear_out.weight': t([D, 3 + lat]),
      'autoencoder.decoder.init_pair_repr_factory.linear_out.weight': t([P, 5]),
      'autoencoder.decoder.pair_to_single.0.norm.weight': t([P], 0.1),
      'autoencoder.decoder.pair_to_single.0.linear.weight': t([D, P]),
      'autoencoder.decoder.logit_linear.0.weight': t([D], 0.1), 'autoencoder.decoder.logit_linear.1.weight': t([nTypes, D]),
      'autoencoder.decoder.struct_linear.0.weight': t([D], 0.1), 'autoencoder.decoder.struct_linear.1.weight': t([111, D]),
      'autoencoder.decoder.atom_presence_linear.0.weight': t([D], 0.1), 'autoencoder.decoder.atom_presence_linear.1.weight': t([37, D]),
    };
    addCondTransitions(dw, 'autoencoder.decoder', C);
    addTokenLayer(dw, 'autoencoder.decoder.transformer_layers.0', { D, C, P, H });
    addPairUpdate(dw, 'autoencoder.decoder.pair_update_layers.0', { D, P, TRI });
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL(dw, { ctx });
    const cfg = { token_dim: D, dim_cond: C, nheads: H, nlayers: 1, latent_z_dim: lat, n_residue_types: nTypes, pair_repr_dim: P, tri_mult_c: TRI, pair_write: 'hadamard', feats_seq: ['ca_coors_nm', 'z_latent_seq'] };
    const dec = await gl.decode(batch, {
      n, caNm: new Float32Array(n * 3), z: new Float32Array(n * lat), seq: new Int32Array([0, 0]), cfg,
      pairFeats: t([n * n * 5]).data,
    });
    assert.equal(dec.residueType.length, n);
    assert.ok(ctx.calls.some((c) => c.name === 'pair2single-pool'));
    assert.ok(ctx.calls.some((c) => c.name === 'pair2single-add'));
    assert.ok(ctx.calls.some((c) => c.name === 'pairwrite1-hadamard'));

    // Without init_pair_repr_factory weight, mismatched pairFeats length must throw loudly.
    delete dw['autoencoder.decoder.init_pair_repr_factory.linear_out.weight'];
    const gl2 = new Rfd4pModelGL(dw, { ctx: makeMockGLContext() });
    await assert.rejects(
      () => gl2.decode(batch, {
        n, caNm: new Float32Array(n * 3), z: new Float32Array(n * lat), seq: new Int32Array([0, 0]), cfg,
        pairFeats: new Float32Array(7),
      }),
      /pairFeats length 7 does not match/,
    );
  }
});

test('Finding 9: WebGPU gemmSource with noSubgroups and inNorm=ln emits zero subgroup builtins', async () => {
  const dev = makeMockGpuDevice({ subgroups: false, f16: false });
  const eng = new Rfd4pEngine(dev);
  assert.equal(eng.noSubgroups, true);
  eng.gemmVariant = { ...eng.gemmVariant, direct: false };
  const a = eng.buffer('a', 64 * 64);
  const b = eng.weight('b', new Float32Array(128 * 64), false);
  const c = eng.buffer('c', 64 * 128);
  const bias = eng.weight('bias', new Float32Array(2 * 128), false);
  const step = await eng.gemm({
    m: 64, n: 128, k: 64, a, b, c, bias, inNorm: 'ln', noSmall: true,
    A: { m: 64, k: 1 }, B: { n: 64, k: 1 }, C: { m: 128, n: 1 },
  });
  const code = step.pipeline.shader.code;
  assert.match(code, /var<workgroup> lnRed: array<vec4<f32>, 128>;/);
  assert.doesNotMatch(code, /enable subgroups;/);
  assert.doesNotMatch(code, /\bsubgroup\w*/);
});

test('Finding 10: parseSafetensors validates shape byte-size agreement and rejects invalid shapes', () => {
  const mkSt = (headerObj, payloadBytes) => {
    const hdr = new TextEncoder().encode(JSON.stringify(headerObj));
    const buf = new ArrayBuffer(8 + hdr.byteLength + payloadBytes);
    new DataView(buf).setBigUint64(0, BigInt(hdr.byteLength), true);
    new Uint8Array(buf, 8, hdr.byteLength).set(hdr);
    return buf;
  };
  // Mismatched byte lengths (too short and too long).
  assert.throws(() => parseSafetensors(mkSt({ x: { dtype: 'F32', shape: [4], data_offsets: [0, 8] } }, 32)), /requires 16 bytes, got 8/);
  assert.throws(() => parseSafetensors(mkSt({ x: { dtype: 'F32', shape: [4], data_offsets: [0, 32] } }, 32)), /requires 16 bytes, got 32/);
  // Negative, non-integer, non-array, and huge shapes.
  assert.throws(() => parseSafetensors(mkSt({ x: { dtype: 'F32', shape: [-2, 2], data_offsets: [0, 16] } }, 16)), /invalid shape/);
  assert.throws(() => parseSafetensors(mkSt({ x: { dtype: 'F32', shape: [1.5], data_offsets: [0, 4] } }, 16)), /invalid shape/);
  assert.throws(() => parseSafetensors(mkSt({ x: { dtype: 'F32', shape: 'bad', data_offsets: [0, 4] } }, 16)), /missing or malformed shape/);
  assert.throws(() => parseSafetensors(mkSt({ x: { dtype: 'F32', shape: [1e12, 1e12], data_offsets: [0, 4] } }, 16)), /requires .* bytes, got 4/);
  // Valid 0-D scalar and zero-sized tensor.
  const okScalar = parseSafetensors(mkSt({ s: { dtype: 'F32', shape: [], data_offsets: [0, 4] } }, 4));
  assert.equal(okScalar.tensors.s.data.length, 1);
  const okEmpty = parseSafetensors(mkSt({ e: { dtype: 'F32', shape: [0, 4], data_offsets: [0, 0] } }, 0));
  assert.equal(okEmpty.tensors.e.data.length, 0);
});

test('WebGPU, WebGL, and exporter hardening invariants (including Finding 6)', () => {
  const trunkSrc = fs.readFileSync('webgpu/rfd4p/trunk.js', 'utf8');
  assert.match(trunkSrc.slice(trunkSrc.indexOf('simStepProgram'), trunkSrc.indexOf('simStepProgram') + 2000), /if\s*\(t\s*>\s*0\.0\)/);
  const engineSrc = fs.readFileSync('webgpu/rfd4p/engine.js', 'utf8');
  assert.match(engineSrc, /vecAStock\s*=\s*!this\.noSubgroups/);
  assert.match(engineSrc, /vecBStock\s*=\s*!this\.noSubgroups/);
  assert.match(fs.readFileSync('webgpu/rfd4p/decoder.js', 'utf8'), /const padRows = this\.outPad - this\.outDim/);
  assert.match(fs.readFileSync('webgl/rfd4p/model.js', 'utf8'), /`to-zplanes-\$\{P\}`/);

  const pyRes = JSON.parse(execFileSync('python3', ['-c', `
import json, struct, tempfile, pathlib, numpy as np, tools.export_rfd4p_model as m
qs, ss = m.quantise_int8(np.full((1, 64), 1e-6, dtype=np.float32))
qz, sz = m.quantise_int8(np.zeros((1, 64), dtype=np.float32))
ql, sl = m.quantise_int8(np.full((1, 64), 8e6, dtype=np.float32))
def write_st(path, tensors):
  hdr = {}
  chunks = []
  off = 0
  for k, arr in tensors.items():
    raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    hdr[k] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
    chunks.append(raw)
    off += len(raw)
  hb = json.dumps(hdr).encode("utf-8")
  path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(chunks))
def raises_ve(fn, needle=None):
  try:
    fn()
    return False
  except ValueError as err:
    return (needle is None) or (needle in str(err))
with tempfile.TemporaryDirectory() as td:
  tdp = pathlib.Path(td)
  nan_st = tdp / "nan.safetensors"
  write_st(nan_st, {"nn.bad.weight": np.array([np.nan], dtype=np.float32)})
  big_st = tdp / "big.safetensors"
  write_st(big_st, {"nn.transformer_layers.0.mhba.mha.to_qkv.weight": np.full((64, 64), 1e7, dtype=np.float32)})
  nan_bundle = raises_ve(lambda: m.export_bundle(nan_st, None, tdp / "out_nan", fmt="f16"), "nn.bad.weight")
  big_bundle = raises_ve(lambda: m.export_bundle(big_st, None, tdp / "out_big", fmt="int8"), "to_qkv.weight")
print(json.dumps({
  "ae_dec_pair": bool(m.QUANTIZE_LAYER_RE.search("autoencoder.decoder.pair_update_layers.0.tri_mult_out.linear_a_p.weight")),
  "ae_enc_p2s": bool(m.QUANTIZE_LAYER_RE.search("autoencoder.encoder.pair_to_single.0.linear.weight")),
  "init_pair": bool(m.QUANTIZE_LAYER_RE.search("autoencoder.encoder.init_pair_repr_factory.linear_out.weight")),
  "small_nonzero": bool(float(ss[0]) > 0 and int(qs[0]) > 0),
  "zero_exact": bool(float(sz[0]) == 0.0 and int(qz[0]) == 0),
  "valid_large": bool(np.isfinite(float(sl[0])) and float(sl[0]) <= 65504.0 and int(ql[0]) == 127),
  "reject_nan": raises_ve(lambda: m.quantise_int8(np.array([[np.nan] * 64], dtype=np.float32))),
  "reject_inf": raises_ve(lambda: m.quantise_int8(np.array([[np.inf] * 64], dtype=np.float32))),
  "reject_neg_inf": raises_ve(lambda: m.quantise_int8(np.array([[-np.inf] * 64], dtype=np.float32))),
  "reject_overflow": raises_ve(lambda: m.quantise_int8(np.full((1, 64), 1e7, dtype=np.float32))),
  "reject_bundle_nan": nan_bundle,
  "reject_bundle_overflow": big_bundle,
}))`], { encoding: 'utf8' }));
  assert.deepEqual(pyRes, {
    ae_dec_pair: true, ae_enc_p2s: true, init_pair: false,
    small_nonzero: true, zero_exact: true, valid_large: true,
    reject_nan: true, reject_inf: true, reject_neg_inf: true, reject_overflow: true,
    reject_bundle_nan: true, reject_bundle_overflow: true,
  });
});

test('RFD4P parity: stock defaults, AE LayerNorm heads, abs_coors, pair_rep_factory, empty pair_cond, dynamic SwiGLU, pairWrite validation', async () => {
  // Stock defaults & weight-inferred AE normType
  const defSpec = resolveTrunkSpec({});
  assert.equal(defSpec.pairWrite, 'sum');
  assert.equal(defSpec.normType, 'layernorm');
  assert.equal(defSpec.hasBias.triMult, true);
  assert.equal(resolveTrunkSpec({ latent_dim: 16 }).latentDim, 16);
  const rmsAeWeights = { 'autoencoder.decoder.transformer_layers.0.mhba.mha.node_norm.weight': t([8]) };
  assert.equal(resolveAutoencoderSpec('decoder', {}, rmsAeWeights).normType, 'rmsnorm');
  assert.equal(resolveAutoencoderSpec('decoder', {}).absCoors, true);
  assert.equal(resolveAutoencoderSpec('decoder', { abs_coors: false }).absCoors, false);

  // AE output heads always use LayerNorm (with mean subtraction & bias) even under rmsnorm_torch_fused,
  // and decoder honors abs_coors=true (adds caNm) vs abs_coors=false (local frame).
  const n = 2; const D = 8; const C = 4; const H = 2; const lat = 4; const nTypes = 5;
  const dw = {
    'autoencoder.decoder.init_repr_factory.linear_out.weight': t([D, 3 + lat]),
    'autoencoder.decoder.logit_linear.0.weight': { data: new Float32Array(D).fill(1), shape: [D] },
    'autoencoder.decoder.logit_linear.0.bias': { data: new Float32Array(D).fill(0.5), shape: [D] },
    'autoencoder.decoder.logit_linear.1.weight': { data: new Float32Array(nTypes * D).fill(1), shape: [nTypes, D] },
    'autoencoder.decoder.struct_linear.0.weight': { data: new Float32Array(D).fill(1), shape: [D] },
    'autoencoder.decoder.struct_linear.0.bias': { data: new Float32Array(D).fill(0.6), shape: [D] },
    'autoencoder.decoder.struct_linear.1.weight': { data: new Float32Array(111 * D).fill(0), shape: [111, D] },
    'autoencoder.decoder.atom_presence_linear.0.weight': { data: new Float32Array(D).fill(1), shape: [D] },
    'autoencoder.decoder.atom_presence_linear.1.weight': { data: new Float32Array(37 * D).fill(0), shape: [37, D] },
    'autoencoder.decoder.atom_presence_linear.1.bias': { data: new Float32Array(37).fill(1), shape: [37] },
  };
  for (let d = 0; d < D; d += 1) dw['autoencoder.decoder.struct_linear.1.weight'].data[d] = 1; // slot-0 x = sum(ln(s))
  addCondTransitions(dw, 'autoencoder.decoder', C);
  addTokenLayer(dw, 'autoencoder.decoder.transformer_layers.0', { D, C, P: 0, H });
  const batch = {
    padding_mask: new Uint8Array([1, 1]), is_in_context_conditioning: new Uint8Array([0, 0]),
    supports_local_latent: new Uint8Array([1, 1]), token_type: new Int32Array([0, 0]),
    atom37_mask: new Uint8Array(n * 37).fill(1), coords_nm: new Float32Array(n * 37 * 3),
  };
  const caNm = new Float32Array([10, 20, 30, -5, 4, 2]);
  const decBaseCfg = {
    token_dim: D, dim_cond: C, nheads: H, nlayers: 1, latent_z_dim: lat, n_residue_types: nTypes,
    norm_type: 'rmsnorm_torch_fused', feats_seq: ['ca_coors_nm', 'z_latent_seq'],
  };
  const decAbs = decodeLatentsCpu(batch, { n, caNm, z: new Float32Array(n * lat), seq: new Int32Array([0, 0]), weights: dw, cfg: { ...decBaseCfg, abs_coors: true } });
  const decRel = decodeLatentsCpu(batch, { n, caNm, z: new Float32Array(n * lat), seq: new Int32Array([0, 0]), weights: dw, cfg: { ...decBaseCfg, abs_coors: false } });
  // Because LayerNorm subtracts mean and adds bias=0.6 across D=8, sum(ln(s)) === 4.8 exactly!
  // abs_coors=true keeps absolute prediction; abs_coors=false adds caNm.
  assert.ok(Math.abs(decAbs.coorsNm[0] - 4.8) < 1e-4, `expected LayerNorm head output 4.8, got ${decAbs.coorsNm[0]}`);
  assert.ok(Math.abs(decRel.coorsNm[0] - (decAbs.coorsNm[0] + 10)) < 1e-4);
  assert.ok(Math.abs(decRel.coorsNm[1] - (decAbs.coorsNm[1] + 20)) < 1e-4);
  assert.ok(Math.abs(decRel.coorsNm[2] - (decAbs.coorsNm[2] + 30)) < 1e-4);

  // AE pair_rep_factory detection, feature computation, strict missing-input error, and WebGPU explicit refusal
  const P = 4; const TRI = 4;
  const dwPair = {
    ...dw,
    'autoencoder.decoder.pair_rep_factory.linear_out.weight': t([P, 2]),
  };
  addTokenLayer(dwPair, 'autoencoder.decoder.transformer_layers.0', { D, C, P, H });
  addPairUpdate(dwPair, 'autoencoder.decoder.pair_update_layers.0', { D, P, TRI });
  const pairSpec = resolveAutoencoderSpec('decoder', { ...decBaseCfg, pair_repr_dim: P, tri_mult_c: TRI }, dwPair);
  assert.equal(pairSpec.hasPairTrack, true);
  assert.throws(
    () => decodeLatentsCpu(batch, { n, caNm, z: new Float32Array(n * lat), seq: new Int32Array([0, 0]), weights: dwPair, cfg: { ...decBaseCfg, pair_repr_dim: P, tri_mult_c: TRI } }),
    /pairFeats.*required/,
  );
  const decPairOk = decodeLatentsCpu(batch, {
    n, caNm, z: new Float32Array(n * lat), seq: new Int32Array([0, 0]), weights: dwPair,
    pairFeats: t([n * n * 2]).data, cfg: { ...decBaseCfg, pair_repr_dim: P, tri_mult_c: TRI },
  });
  assert.ok(decPairOk.coorsNm.every(Number.isFinite));
  const glPair = new Rfd4pModelGL(dwPair, { ctx: makeMockGLContext() });
  const glDec = await glPair.decode(batch, {
    n, caNm, z: new Float32Array(n * lat), seq: new Int32Array([0, 0]),
    pairFeats: t([n * n * 2]).data, cfg: { ...decBaseCfg, pair_repr_dim: P, tri_mult_c: TRI },
  });
  assert.ok(glDec.coorsNm.every(Number.isFinite));
  assert.throws(
    () => new Rfd4pDecoderGpu(makeMockGpuDevice(), dwPair, { ...decBaseCfg, pair_repr_dim: P, tri_mult_c: TRI }),
    /pair track/,
  );

  // Trunk with feats_pair_cond=[] and non-4x SwiGLU expansion (2x) on CPU and WebGL2
  const sw2W = {
    'nn.cond_factory.linear_out.weight': t([C, 4]),
    'nn.init_repr_factory.linear_out.weight': t([D, 4]),
    'nn.pair_repr_builder.init_repr_factory.linear_out.weight': t([P, 4]),
    'nn.pair_repr_builder.init_repr_factory.ln_out.weight': t([P], 0.1),
    'nn.ca_linear.0.weight': t([D], 0.1), 'nn.ca_linear.1.weight': t([3, D]),
    'nn.local_latents_linear.0.weight': t([D], 0.1), 'nn.local_latents_linear.1.weight': t([lat, D]),
  };
  addCondTransitions(sw2W, 'nn', C);
  addTokenLayer(sw2W, 'nn.transformer_layers.0', { D, C, P, H });
  sw2W['nn.transformer_layers.0.transition.transition.swish_linear.0.weight'] = t([2 * (2 * D), D]);
  sw2W['nn.transformer_layers.0.transition.transition.linear_out.weight'] = t([D, 2 * D]);
  const sw2Cfg = {
    token_dim: D, dim_cond: C, pair_repr_dim: P, nheads: H, nlayers: 1, latent_z_dim: lat,
    update_pair_repr: false, use_tri_mult: false, norm_type: 'rmsnorm', feats_pair_cond: [],
    recycle: { enabled: false }, sequence_readout: { enabled: false },
  };
  const sw2Cpu = forwardTrunkCpu(n, { cond0: t([n, 4]).data, seq: t([n, 4]).data, pair: t([n * n, 4]).data, pairCond: new Float32Array(0) }, new Uint8Array([1, 1]), sw2W, sw2Cfg, 1);
  assert.ok(sw2Cpu.bb_ca.every(Number.isFinite));
  const glSw2 = new Rfd4pModelGL(sw2W, { ctx: makeMockGLContext() });
  const sw2Gl = await glSw2.forwardTrunk(n, { cond0: t([n, 4]).data, seq: t([n, 4]).data, pair: t([n * n, 4]).data, pairCond: new Float32Array(0) }, new Uint8Array([1, 1]), sw2Cfg, 1);
  assert.ok(sw2Gl.bb_ca.every(Number.isFinite));

  // Unrecognized pairWrite must throw RangeError in CPU pairReprUpdate and WebGL2 _pairWrite
  assert.throws(
    () => pairReprUpdate(new Float32Array(n * D), new Float32Array(n * n * P), new Uint8Array([1, 1]), n, D, P, TRI, false, 'none', {}, 'pu'),
    RangeError,
  );
});

test('RFD4P flow & feature parity: vf/sc modes, gt.p, center_every_step, x_1 param, >256 pair bins, custom embed dims, F12/F14', () => {
  const emit = new Uint8Array([1, 1, 0]);
  const rng = seededRng(7);
  // vf and sc sampling modes + center_every_step + output_parameterization='x_1'
  for (const mode of ['vf', 'sc', 'vf_tsr']) {
    const x = new Float32Array([1, 2, 3, 5, 6, 7, 100, 200, 300]);
    const raw = new Float32Array([2, 3, 4, 6, 7, 8, 0, 0, 0]);
    const x1 = simulationStep({
      x, v: raw, t: 0.5, dt: 0.1, gt: 0.2, emit, dim: 3, rng,
      step: { sampling_mode: mode, sc_scale_noise: 0.5, sc_scale_score: 1.2, center_every_step: true },
      output_parameterization: mode === 'vf' ? 'x_1' : 'v',
    });
    assert.ok(x.every(Number.isFinite) && x1.every(Number.isFinite));
    // Mean over emitted tokens (indices 0, 1) must be ~0 after center_every_step=true, while unemitted token 2 stays zeroed.
    for (let c = 0; c < 3; c += 1) {
      assert.ok(Math.abs((x[c] + x[3 + c]) / 2) < 1e-5, `mode=${mode} axis=${c} not centered`);
    }
    assert.equal(x[6], 0);
  }
  // gt.p != 1
  const gP2 = noiseSchedule(new Float64Array([0.2, 0.5, 0.8]), { mode: 'tan', p: 2, clamp_val: 10 }, { sampling_mode: 'vf' });
  const gP1 = noiseSchedule(new Float64Array([0.2, 0.5, 0.8]), { mode: 'tan', p: 1, clamp_val: 10 }, { sampling_mode: 'vf' });
  assert.ok(Math.abs(gP2[1] - gP1[1]) > 1e-4);

  // pairFeatures with dim=300 (>256) must not wrap Uint8Array or collide with sentinel 255
  const cache = {};
  const caA = new Float32Array([0, 0, 0, 0, 0, 10]); // dist=10 -> bin=299
  const pf = pairFeatures(
    { padding_mask: new Uint8Array([1, 1]), is_in_context_conditioning: new Uint8Array([0, 0]) },
    { n: 2, caNm: caA, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 300, min: 0.1, max: 3.0 }, cache },
  );
  assert.equal(pf.data[1 * 300 + 299], 1);
  assert.equal(pf.data[1 * 300 + 43], 0); // 299 % 256 would have been 43

  // Custom embedding dims, cond_residue_type (F14), cond_a37coors_internal_nm NaN masking (F12), custom AE element emb stride
  const customW = {
    'nn.init_repr_factory.feat_creators.0.embedding.weight': t([4, 12]),
    'nn.init_repr_factory.feat_creators.1.embedding.weight': t([22, 10]),
    'autoencoder.encoder.init_repr_factory.feat_creators.0.element_embedding.weight': t([120, 12]),
    'autoencoder.encoder.init_repr_factory.feat_creators.0.charge_embedding.weight': t([16, 6]),
  };
  const coordsWithNan = new Float32Array(2 * 37 * 3);
  coordsWithNan[0] = NaN;
  const seqF = trunkSeqFeatures(
    {
      padding_mask: new Uint8Array([1, 1]),
      is_in_context_conditioning: new Uint8Array([0, 0]),
      supports_local_latent: new Uint8Array([1, 1]),
      token_type: new Int32Array([1, 2]),
      cond_seq: new Int32Array([3, 0]),
      atom37_mask: new Uint8Array(2 * 37).fill(1),
      coords_nm: coordsWithNan,
      cond_coords_mask: new Uint8Array([1, 1]),
      cond_atom37_coords: coordsWithNan,
      cond_atom37_mask: new Uint8Array(2 * 37).fill(1),
    },
    {
      n: 2,
      xt: { bb_ca: new Float32Array(6), local_latents: new Float32Array(8) },
      feats: ['token_type', 'cond_residue_type', 'cond_a37coors_internal_nm'],
      weights: customW,
      latentDim: 4,
      nResidueTypes: 21,
    },
  );
  assert.equal(seqF.dim, 12 + 10 + 148);
  assert.ok(seqF.data.every(Number.isFinite));
  const encF = encoderSeqFeatures(
    {
      padding_mask: new Uint8Array([1, 1]),
      atom37_mask: new Uint8Array(2 * 37).fill(1),
      coords_nm: new Float32Array(2 * 37 * 3),
      atom37_element: new Int32Array(2 * 37).fill(6),
      atom37_charge: new Int32Array(2 * 37).fill(0),
    },
    { n: 2, cfg: { feats_seq: ['atom37_element_charge_embedding'] }, weights: customW },
  );
  assert.equal(encF.dim, 37 * (12 + 6));
});

test('RFD4P WebGPU generality & F3 multi-bucket recycle_remaining: non-768/12 shapes, no QK-norm, unfused tri, P=0, custom dist', async () => {
  // Non-canonical WebGPU trunk: D=256, H=4, P=128, C=128, T=96 (non-64-multiple -> unfused tri fallback),
  // use_qkln=false, pair_write='sum', tri_mult_gate='silu', feats_pair_cond=[], output_parameterization='x_1',
  // multi-bucket recycle_remaining (conditioning_dim=3, nRecycle=4 -> 3 distinct condSlots).
  const D = 256; const P = 128; const C = 128; const H = 4; const T = 96; const lat = 8; const nTypes = 21;
  const zero = (sh) => ({ data: new Float32Array(sh.reduce((a, b) => a * b, 1)), shape: sh });
  const w = {
    'nn.cond_factory.linear_out.weight': zero([C, 32]),
    'nn.transition_c_1.swish_linear.0.weight': zero([2 * 160, C]),
    'nn.transition_c_1.linear_out.weight': zero([C, 160]),
    'nn.transition_c_2.swish_linear.0.weight': zero([2 * 160, C]),
    'nn.transition_c_2.linear_out.weight': zero([C, 160]),
    'nn.init_repr_factory.linear_out.weight': zero([D, 20]),
    'nn.pair_repr_builder.init_repr_factory.linear_out.weight': zero([P, 24]),
    'nn.pair_repr_builder.init_repr_factory.ln_out.weight': zero([P]),
    'nn.s_cycle_norm.weight': zero([D]), 'nn.s_cycle_proj.weight': zero([D, D]),
    'nn.z_cycle_norm.weight': zero([P]), 'nn.z_cycle_proj.weight': zero([P, P]),
    'nn.ca_linear.0.weight': zero([D]), 'nn.ca_linear.1.weight': zero([3, D]),
    'nn.local_latents_linear.0.weight': zero([D]), 'nn.local_latents_linear.1.weight': zero([lat, D]),
    'nn.sequence_readout.0.weight': zero([D]), 'nn.sequence_readout.1.weight': zero([nTypes, D]),
  };
  const m = 'nn.transformer_layers.0';
  for (const q of ['mhba.adaln', 'transition.adaln']) {
    w[`${m}.${q}.norm_cond.weight`] = zero([C]);
    w[`${m}.${q}.to_gamma.0.weight`] = zero([D, C]);
    w[`${m}.${q}.to_beta.weight`] = zero([D, C]);
  }
  w[`${m}.mhba.mha.node_norm.weight`] = zero([D]);
  w[`${m}.mhba.mha.to_qkv.weight`] = zero([3 * D, D]);
  w[`${m}.mhba.mha.to_g.weight`] = zero([D, D]);
  w[`${m}.mhba.mha.pair_norm.weight`] = zero([P]);
  w[`${m}.mhba.mha.to_bias.weight`] = zero([H, P]);
  w[`${m}.mhba.mha.to_out_node.weight`] = zero([D, D]);
  w[`${m}.mhba.scale_output.to_adaln_zero_gamma.0.weight`] = zero([D, C]);
  w[`${m}.transition.scale_output.to_adaln_zero_gamma.0.weight`] = zero([D, C]);
  w[`${m}.transition.transition.swish_linear.0.weight`] = zero([2 * 300, D]); // non-64-multiple inner -> two-step SwiGLU
  w[`${m}.transition.transition.linear_out.weight`] = zero([D, 300]);
  const pu = 'nn.pair_update_layers.0';
  w[`${pu}.layer_norm_in.weight`] = zero([D]);
  w[`${pu}.linear_x.weight`] = zero([2 * P, D]);
  for (const dir of ['out', 'in']) {
    const q = `${pu}.tri_mult_${dir}`;
    w[`${q}.layer_norm_in.weight`] = zero([P]);
    w[`${q}.linear_a_p.weight`] = zero([T, P]); w[`${q}.linear_a_g.weight`] = zero([T, P]);
    w[`${q}.linear_b_p.weight`] = zero([T, P]); w[`${q}.linear_b_g.weight`] = zero([T, P]);
    w[`${q}.linear_g.weight`] = zero([P, P]);
    w[`${q}.layer_norm_out.weight`] = zero([T]); w[`${q}.linear_z.weight`] = zero([P, T]);
  }
  w[`${pu}.transition_out.layer_norm.weight`] = zero([P]);
  w[`${pu}.transition_out.linear_1.weight`] = zero([3 * P, P]);
  w[`${pu}.transition_out.linear_2.weight`] = zero([P, 3 * P]);

  const cfg = {
    token_dim: D, pair_repr_dim: P, dim_cond: C, nheads: H, nlayers: 1, tri_mult_c: T,
    latent_z_dim: lat, n_residue_types: nTypes, norm_type: 'rmsnorm', use_qkln: false,
    pair_write: 'sum', tri_mult_gate: 'silu', feats_pair_cond: [],
    feats_pair_repr: ['xt_bb_ca_pair_dists', 'seq_sep'], feats_seq: ['xt_bb_ca', 'xt_local_latents'], xt_pair_dist_dim: 16,
    recycle: { enabled: true, conditioning_dim: 3 },
    output_parameterization: { bb_ca: 'x_1', local_latents: 'v' },
  };
  const trunk = new Rfd4pTrunkGpu(makeMockGpuDevice({ subgroups: true, f16: false }), w, cfg);
  assert.equal(trunk.canFusePairDists, true);
  assert.equal(trunk.triCanFuse, false);
  const c0 = new Float32Array(32).fill(0.1);
  const c2 = new Float32Array(32).fill(0.2);
  const c1 = new Float32Array(32).fill(0.3);
  const cRem0 = new Float32Array(32).fill(0.4);
  const out = await trunk.forward(3, {
    seq: new Float32Array(3 * 20), cond0: c0, condCycles: [c0, c2, c1, cRem0],
    pair: new Float32Array(9 * 24), pairCond: new Float32Array(0),
  }, 4);
  assert.equal(out.bb_ca.length, 9);
  assert.equal(trunk.condSlots, 4);
  assert.ok(trunk.extraPassPrograms.size >= 2);

  // WebGPU AE decoder & encoder with non-canonical D=128, H=4, C=64 and rmsnorm_torch_fused still use LN on output heads
  const dAe = 128; const hAe = 4; const cAe = 64;
  const decW = {
    'autoencoder.decoder.init_repr_factory.linear_out.weight': zero([dAe, 3 + lat]),
    'autoencoder.decoder.logit_linear.0.weight': zero([dAe]), 'autoencoder.decoder.logit_linear.0.bias': zero([dAe]),
    'autoencoder.decoder.logit_linear.1.weight': zero([nTypes, dAe]),
    'autoencoder.decoder.struct_linear.0.weight': zero([dAe]), 'autoencoder.decoder.struct_linear.0.bias': zero([dAe]),
    'autoencoder.decoder.struct_linear.1.weight': zero([111, dAe]),
    'autoencoder.decoder.atom_presence_linear.0.weight': zero([dAe]), 'autoencoder.decoder.atom_presence_linear.0.bias': zero([dAe]),
    'autoencoder.decoder.atom_presence_linear.1.weight': zero([37, dAe]),
  };
  addCondTransitions(decW, 'autoencoder.decoder', cAe);
  addTokenLayer(decW, 'autoencoder.decoder.transformer_layers.0', { D: dAe, C: cAe, P: 0, H: hAe });
  const decGpu = new Rfd4pDecoderGpu(makeMockGpuDevice({ subgroups: true, f16: false }), decW, {
    token_dim: dAe, dim_cond: cAe, nheads: hAe, nlayers: 1, latent_z_dim: lat, n_residue_types: nTypes,
    norm_type: 'rmsnorm_torch_fused', abs_coors: true,
  });
  await decGpu.record(2, 3 + lat, 0);
  const headNorms = decGpu.decodeProgram.steps.filter((s) => s.label.startsWith('ln ') && s.label.includes(`x${dAe}`));
  assert.equal(headNorms.length, 1, 'AE decoder shared output head norm must use LayerNorm under rmsnorm_torch_fused');
  assert.equal(decGpu.spec.absCoors, true);

  const encW = {
    'autoencoder.encoder.init_repr_factory.linear_out.weight': zero([dAe, 148]),
    'autoencoder.encoder.latent_decoder_mean_n_log_scale.0.weight': zero([dAe]),
    'autoencoder.encoder.latent_decoder_mean_n_log_scale.0.bias': zero([dAe]),
    'autoencoder.encoder.latent_decoder_mean_n_log_scale.1.weight': zero([2 * lat, dAe]),
  };
  addCondTransitions(encW, 'autoencoder.encoder', cAe);
  addTokenLayer(encW, 'autoencoder.encoder.transformer_layers.0', { D: dAe, C: cAe, P: 0, H: hAe });
  const encGpu = new Rfd4pEncoderGpu(makeMockGpuDevice({ subgroups: true, f16: false }), encW, {
    token_dim: dAe, dim_cond: cAe, nheads: hAe, nlayers: 1, latent_z_dim: lat, norm_type: 'rmsnorm_torch_fused',
  });
  await encGpu.record(2, 148);
  assert.ok(encGpu.encodeProgram.steps.some((s) => s.label.startsWith('ln ') && s.label.includes(`x${dAe}`)));

  // F3: CPU trunk passes distinct per-cycle recycle_remaining conditioning vectors
  const condCheck = trunkCondFeatures(
    { padding_mask: new Uint8Array([1, 1]), is_in_context_conditioning: new Uint8Array([0, 0]) },
    { n: 2, t: { bb_ca: 0.5, local_latents: 0.5 }, recycleRemaining: 2, feats: ['recycle_remaining'], recycleDim: 3 },
  );
  assert.deepEqual(Array.from(condCheck.data.slice(0, 3)), [0, 0, 1]);
});

test('Audit regressions (#1-#9): WebGL zplanes/pairDists, flat-array model-spec, features cache/wrappers, flow sc/noiseSchedule, mmCIF rounding, centering', async () => {
  // #1: WebGL _pairToSingle unpacks z.zplanes and zp guards non-divisible TRI / transition hidden / debug flags
  {
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL({
      'p2s.norm.weight': t([8], 0.1),
      'p2s.linear.weight': t([8, 8]),
    }, { ctx });
    let repacked = false;
    gl._repackPacked = () => { repacked = true; return ctx.tensor(4 * 8); };
    const sOut = gl._pairToSingle(ctx.tensor(2 * 8), { zplanes: ctx.tensor(4 * 8) }, ctx.tensor(2), new Uint8Array([1, 1]), 2, 8, 8, 'p2s', 'layer_norm', 1e-5);
    assert.equal(repacked, true);
    sOut.free();

    const glSrc = fs.readFileSync('webgl/rfd4p/model.js', 'utf8');
    assert.match(glSrc, /!this\.noPacked && !this\.no48 && !this\.noKeepPlanes && !this\.noPwView && !this\.residFp32/);
    assert.match(glSrc, /TRI > 0 && TRI % 8 === 0 && TW % \(TRI \/ 8\) === 0 && activePairUpdatesOk/);
  }

  // #2: WebGL _pairDists rejects negative/OOB offset and CPU/WebGL pairDistsOnGpu skips _pairDists when distOffset < 0
  {
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL({ 'nn.pair_repr_builder.init_repr_factory.linear_out.weight': t([8, 6]) }, { ctx });
    assert.throws(() => gl._pairDists(ctx.tensor(32), 2, 8, { offset: -1, dim: 4, min: 0.1, max: 3, caNm: new Float32Array(6) }, ctx.tensor(2), 'nn.pair_repr_builder.init_repr_factory.linear_out.weight'), /invalid offset/);
    assert.throws(() => gl._pairDists(ctx.tensor(32), 2, 8, { offset: 4, dim: 4, min: 0.1, max: 3, caNm: new Float32Array(6) }, ctx.tensor(2), 'nn.pair_repr_builder.init_repr_factory.linear_out.weight'), /exceeds pair feature width/);
  }

  // #3: resolveTrunkSpec & resolveAutoencoderSpec handle flat Float32Array weights without explicit .shape
  {
    const flatTrunk = {
      'nn.init_repr_factory.linear_out.weight': new Float32Array(24 * 10),
      'nn.transformer_layers.0.mhba.mha.node_norm.weight': new Float32Array(24),
      'nn.transformer_layers.0.mhba.mha.to_bias.bias': new Float32Array(4),
      'nn.cond_factory.ln_out.weight': new Float32Array(16),
      'nn.pair_repr_builder.init_repr_factory.linear_out.weight': new Float32Array(12 * 8),
      'nn.pair_repr_builder.init_repr_factory.ln_out.weight': new Float32Array(12),
      'nn.pair_repr_builder.cond_factory.linear_out.weight': new Float32Array(8 * 4),
      'nn.pair_repr_builder.cond_factory.ln_out.weight': new Float32Array(8),
      'nn.pair_update_layers.0.tri_mult_outgoing.linear_a_p.weight': new Float32Array(10 * 12),
      'nn.pair_update_layers.0.tri_mult_outgoing.layer_norm_out.weight': new Float32Array(10),
      'nn.local_latents_linear.1.bias': new Float32Array(6),
      'nn.sequence_readout.1.bias': new Float32Array(25),
    };
    const ts = resolveTrunkSpec({}, flatTrunk);
    assert.equal(ts.D, 24);
    assert.equal(ts.H, 4);
    assert.equal(ts.C, 16);
    assert.equal(ts.pairDim, 12);
    assert.equal(ts.pairCondDim, 8);
    assert.equal(ts.triMultC, 10);
    assert.equal(ts.latentDim, 6);
    assert.equal(ts.nResidueTypes, 25);
    assert.equal(ts.hasPairUpdate[0], true);
    assert.equal(ts.useTriMult, true);

    const flatDec = {
      'autoencoder.decoder.init_repr_factory.linear_out.weight': new Float32Array(24 * 9),
      'autoencoder.decoder.transformer_layers.0.mhba.mha.node_norm.weight': new Float32Array(24),
      'autoencoder.decoder.transformer_layers.0.mhba.adaln.norm_cond.weight': new Float32Array(12),
      'autoencoder.decoder.logit_linear.1.bias': new Float32Array(30),
    };
    const ds = resolveAutoencoderSpec('decoder', { nheads: 4 }, flatDec);
    assert.equal(ds.D, 24);
    assert.equal(ds.C, 12);
    assert.equal(ds.nResidueTypes, 30);
  }

  // #4 & #9: { tensors } wrapper, x1_bb_pair_dists_nm, pairFeatures cache key/version, dist.dim=2, x1_pair_dist_* in AE
  {
    const wrappedW = {
      tensors: {
        'nn.init_repr_factory.feat_creators.0.embedding.weight': t([22, 10]),
      },
    };
    const batch = {
      padding_mask: new Uint8Array([1, 1]),
      is_in_context_conditioning: new Uint8Array([0, 0]),
      supports_local_latent: new Uint8Array([1, 1]),
      token_type: new Int32Array([0, 0]),
      cond_seq: new Int32Array([1, 2]),
      atom37_mask: new Uint8Array(2 * 37).fill(1),
      coords_nm: new Float32Array(2 * 37 * 3),
    };
    const sf = trunkSeqFeatures(batch, {
      n: 2, xt: { bb_ca: new Float32Array(6), local_latents: new Float32Array(8) },
      feats: ['cond_residue_type'], weights: wrappedW, latentDim: 4, nResidueTypes: 21,
    });
    assert.equal(sf.dim, 10);

    const cache = {};
    const ca0 = new Float32Array([0, 0, 0, 0.2, 0, 0]);
    const ca1 = new Float32Array([0, 0, 0, 2.0, 0, 0]);
    // #9: dist.dim === 2 must not produce NaN limits (0/0)
    const pf2 = pairFeatures(batch, { n: 2, caNm: ca0, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 2, min: 0.5, max: 3.0 }, cache });
    assert.equal(pf2.data[1 * 2 + 0], 1); // r=0.2 < 0.5 -> bin 0
    assert.equal(pf2.data[1 * 2 + 1], 0);
    const pf2b = pairFeatures(batch, { n: 2, caNm: ca1, feats: ['xt_bb_ca_pair_dists'], dist: { dim: 2, min: 0.5, max: 3.0 }, cache });
    assert.equal(pf2b.data, pf2.data); // mutated in place
    assert.equal(pf2b.version, pf2.version + 1);
    assert.equal(pf2b.data._pairVersion, pf2b.version);
    assert.equal(pf2b.data[1 * 2 + 0], 0);
    assert.equal(pf2b.data[1 * 2 + 1], 1); // r=2.0 > 0.5 -> bin 1

    // Changing feats/dist on same cache object invalidates rather than returning stale shape
    const pfX1 = pairFeatures(batch, { n: 2, caNm: ca1, feats: ['x1_bb_pair_dists_nm', 'xt_bb_ca_pair_dists'], dist: { dim: 4, min: 0.1, max: 3.0 }, cache });
    assert.equal(pfX1.dim, 8);
    assert.equal(pfX1.distOffset, 4);
    const pfX1Next = pairFeatures(batch, { n: 2, caNm: ca0, feats: ['x1_bb_pair_dists_nm', 'xt_bb_ca_pair_dists'], dist: { dim: 4, min: 0.1, max: 3.0 }, cache });
    assert.deepEqual(Array.from(pfX1Next.data.slice(8, 12)), Array.from(pfX1Next.data.slice(12, 16)));
  }

  // #5 & #6: sampling_mode='sc' with sc_scale_score (including t=0) & noiseSchedule default step=vf_tsr
  {
    const xSc = new Float32Array([1.0, -0.5, 0.25]);
    const xSc2 = Float32Array.from(xSc);
    const v = new Float32Array([0.4, 0.2, -0.3]);
    const emit = new Uint8Array([1]);
    simulationStep({
      x: xSc, v, t: 0.0, dt: 0.1, gt: 0.5, emit, dim: 3,
      step: { sampling_mode: 'sc', sc_scale_noise: 0, sc_scale_score: 1.0, t_lim_ode: 1, t_lim_ode_below: 0 },
      rng: seededRng(7),
    });
    simulationStep({
      x: xSc2, v, t: 0.0, dt: 0.1, gt: 0.5, emit, dim: 3,
      step: { sampling_mode: 'sc', sc_scale_noise: 0, sc_scale_score: 2.0, t_lim_ode: 1, t_lim_ode_below: 0 },
      rng: seededRng(7),
    });
    // At t=0: score = -x, so delta = (v - gt * scs * x) * dt
    assert.ok(Math.abs(xSc[0] - (1.0 + (0.4 - 0.5 * 1.0 * 1.0) * 0.1)) < 1e-6);
    assert.ok(Math.abs(xSc2[0] - (1.0 + (0.4 - 0.5 * 2.0 * 1.0) * 0.1)) < 1e-6);

    const ts = new Float32Array([0.2, 0.5, 0.8]);
    const gDefault = noiseSchedule(ts, { mode: 'tan', p: 1, clamp_val: 10 }, { tsr_k: 2, tsr_sigma: 1 });
    const gTsr = noiseSchedule(ts, { mode: 'tan', p: 1, clamp_val: 10 }, { sampling_mode: 'vf_tsr', tsr_k: 2, tsr_sigma: 1 });
    const gVf = noiseSchedule(ts, { mode: 'tan', p: 1, clamp_val: 10 }, { sampling_mode: 'vf', tsr_k: 2, tsr_sigma: 1 });
    assert.deepEqual(Array.from(gDefault), Array.from(gTsr));
    assert.ok(Math.abs(gDefault[1] - gVf[1]) > 1e-4);
  }

  // #7: formatCifCoord uses exact half-to-even rounding and never emits '-0.000'
  {
    const base = { atomName: 'CA', resName: 'ALA', chainId: 'A', resId: 1, insCode: '', element: 'C', bFactor: 0, occupancy: 1 };
    const cif = toCifString([
      { ...base, resId: 1, x: 0.0005, y: 0.0015, z: -0.0004 },
      { ...base, resId: 2, x: 1.0005000001, y: -0.0005, z: -0.0015 },
    ]);
    assert.ok(!cif.includes('-0.000'), 'mmCIF must not contain -0.000');
    assert.match(cif, /\b0\.000 0\.002 0\.000\b/);
    assert.match(cif, /\b1\.001 0\.000 -0\.002\b/);
  }

  // #8: zeroCom and centeringScope in corruptBatch & sampleNoisedTargetBackbone
  {
    const n = 4;
    const emit = { bb_ca: new Uint8Array([1, 1, 1, 1]), local_latents: new Uint8Array([1, 1, 1, 1]) };
    const coordCondMask = new Uint8Array([0, 0, 0, 0]);
    const moleculeIid = new Int32Array([0, 0, 1, 1]);
    const x1 = { bb_ca: new Float32Array(n * 3), local_latents: new Float32Array(n * 4) };
    const cZero = corruptBatch({
      n, x1, partialTDict: { bb_ca: 0, local_latents: 0 }, emit, coordCondMask, moleculeIid,
      rng: seededRng(11), centeringScale: 0.5, latentDim: 4, zeroCom: true, centeringScope: 'none',
    });
    const meanZero = [0, 0, 0];
    for (let i = 0; i < n; i += 1) for (let k = 0; k < 3; k += 1) meanZero[k] += cZero.xt.bb_ca[i * 3 + k] / n;
    assert.ok(Math.hypot(...meanZero) < 1e-5, 'zeroCom=true + scope=none has zero COM');

    const cNoZero = corruptBatch({
      n, x1, partialTDict: { bb_ca: 0, local_latents: 0 }, emit, coordCondMask, moleculeIid,
      rng: seededRng(11), centeringScale: 0.5, latentDim: 4, zeroCom: false, centeringScope: 'none',
    });
    const meanNoZero = [0, 0, 0];
    for (let i = 0; i < n; i += 1) for (let k = 0; k < 3; k += 1) meanNoZero[k] += cNoZero.xt.bb_ca[i * 3 + k] / n;
    assert.ok(Math.hypot(...meanNoZero) > 1e-3, 'zeroCom=false keeps raw COM');

    const cGlobal = sampleNoisedTargetBackbone({
      n, targetBackbone: new Float32Array(n * 3), tBb: 0, emitBbCa: emit.bb_ca, coordCondMask, moleculeIid,
      rng: seededRng(11), centeringScale: 5.0, zeroCom: true, centeringScope: 'global',
    });
    const cPerGroup = sampleNoisedTargetBackbone({
      n, targetBackbone: new Float32Array(n * 3), tBb: 0, emitBbCa: emit.bb_ca, coordCondMask, moleculeIid,
      rng: seededRng(11), centeringScale: 5.0, zeroCom: true, centeringScope: 'per_group',
    });
    // Group 0 gets the same first offset, group 1 differs because global reuses group 0's offset
    assert.ok(Math.abs(cGlobal[0] - cPerGroup[0]) < 1e-5);
    assert.ok(Math.abs(cGlobal[2 * 3] - cPerGroup[2 * 3]) > 1e-3);
  }
});

test('Audit regressions (#10-#23): WebGPU condSlots reuse, pairVersion upload, simStep denom, generic norm, pairWrite n<8/8-split, 16KB wg limits, odd inC, dc>1024, pairCondDim, dist limits & fusion', async () => {
  const zero = (sh) => ({ data: new Float32Array(sh.reduce((a, b) => a * b, 1)), shape: sh });

  // #13 & #14: Generic normSource (width=96, non-128-multiple) supports postNorm+copyX, preNorm, dual, and transpose
  {
    const dev = makeMockGpuDevice({ subgroups: true, f16: false });
    const eng = new Rfd4pEngine(dev);
    const x = eng.buffer('x', 8 * 96);
    const y = eng.buffer('y', 12 * 96);
    const xc = eng.buffer('xc', 8 * 96);
    const w = eng.weight('w', new Float32Array(4 * 96), false);
    const gb = eng.buffer('gb', 8 * 2 * 96);

    const sPost = await eng.norm({ type: 'rms', x, y, rows: 4, width: 96, w, adaln: { gb, postNorm: true }, copyXTo: xc });
    assert.match(sPost.pipeline.shader.code, /@binding\(6\) var<storage, read_write> xCopy/);
    assert.match(sPost.pipeline.shader.code, /xCopy\[yb \+ c\] = xv;/);
    assert.match(sPost.pipeline.shader.code, /let inv2 = inverseSqrt/);

    const sPre = await eng.norm({ type: 'rms', x, y, rows: 4, width: 96, w, preNorm: true });
    assert.match(sPre.pipeline.shader.code, /let inv2 = inverseSqrt/);

    const sDual = await eng.norm({ type: 'ln', x, y, rows: 8, width: 96, w, dual: true, transposeN: 2 });
    assert.match(sDual.pipeline.shader.code, /let groups = select\(1u, p\.pad0, p\.pad0 > 1u\);/);
    assert.match(sDual.pipeline.shader.code, /y\[yb \+ halfRows \* p\.width \+ c\] = xv;/);

    const sPlain = await eng.norm({ type: 'ln', x, y, rows: 4, width: 96, w });
    assert.doesNotMatch(sPlain.pipeline.shader.code, /\(row % p\.pad0\) \* p\.pad0/);
    const sTr = await eng.norm({ type: 'ln', x, y, rows: 4, width: 96, w, transposeN: 2 });
    assert.match(sTr.pipeline.shader.code, /\(row % p\.pad0\) \* p\.pad0/);
  }

  // #15, #16, #17, #18, #22: pairWriteLnIn (n<8 useShA & splitPp=8), transposeLnOut 16KB cap, triProjG f32 tb reuse, odd inC half fallback, exact _distLim
  {
    const dev16k = makeMockGpuDevice({ subgroups: true, f16: true, maxComputeWorkgroupStorageSize: 16384 });
    const eng16k = new Rfd4pEngine(dev16k);
    const z = eng16k.buffer('z', 16 * 384);
    const pp = eng16k.buffer('pp', 8 * 4 * 768);
    eng16k.splitBuf = eng16k.buffer('split', 8 * 4 * 768);
    const zc = eng16k.buffer('zc', 16 * 384);
    const wP = eng16k.weight('wP', new Float32Array(384), false);
    const pwStep = await eng16k.pairWriteLnIn({ z, pp, zc, w: wP, rows: 16, n: 4, P: 384, splitPp: 8 });
    assert.match(pwStep.pipeline.shader.code, /let useShA = \(a1 - a0\) <= 1u;/);
    assert.match(pwStep.pipeline.shader.code, /pp\[idx \+ 7u \* s4\]/);

    // #17a: transposeLnOut with T=256 and 16KB limit falls back to slow path; with 32KB uses fast path
    const xT = eng16k.buffer('xT', 256 * 16);
    const yT = eng16k.buffer('yT', 16 * 256);
    const wT = eng16k.weight('wT', new Float32Array(256), false);
    const trSlow = await eng16k.transposeLnOut({ x: xT, y: yT, rows: 16, nn: 16, w: wT, T: 256 });
    assert.match(trSlow.pipeline.label, /-slow/);
    assert.doesNotMatch(trSlow.pipeline.shader.code, /var<workgroup> sh: array<f32/);

    const eng32k = new Rfd4pEngine(makeMockGpuDevice({ subgroups: true, f16: true, maxComputeWorkgroupStorageSize: 32768 }));
    const trFast = await eng32k.transposeLnOut({
      x: eng32k.buffer('xT', 256 * 16), y: eng32k.buffer('yT', 16 * 256), rows: 16, nn: 16,
      w: eng32k.weight('wT', new Float32Array(256), false), T: 256,
    });
    assert.doesNotMatch(trFast.pipeline.label, /-slow/);

    // #17b: triProjG f32 reuses tb and never declares shOut (keeps workgroup storage <= 12,800B)
    const triStep = await eng16k.triProjG({
      x: eng16k.buffer('tx', 16 * 128),
      w: eng16k.weight('tw', new Float32Array((4 * 128 + 128) * 128), false),
      aT: eng16k.buffer('aT', 128 * 16),
      bT: eng16k.buffer('bT', 128 * 16),
      gz: eng16k.buffer('gz', 16 * 128),
      rows: 16, n: 4, nPad: 4, batchStride: 16, T: 128, P: 128,
    });
    assert.doesNotMatch(triStep.pipeline.shader.code, /var<workgroup> shOut/);
    assert.match(triStep.pipeline.shader.code, /tb\[/);

    // #18: odd inC weight with half=true downgrades to half=false cleanly
    const oddW = eng16k.weight('odd', new Float32Array(3 * 5), true);
    assert.equal(oddW.half, false);
    await eng16k.linear({ x: eng16k.buffer('ox', 2 * 5), w: oddW, y: eng16k.buffer('oy', 2 * 3), rows: 2, inC: 5, outC: 3 });

    // #22: zInitBinAdd emits exact Float32Array _distLim table matching CPU pairFeatures
    const dist = { dim: 5, min: 0.1, max: 3.0 };
    const zBinStep = await eng16k.zInitBinAdd({
      zStatic: eng16k.buffer('zs', 4 * 128),
      wLnBins: eng16k.weight('wb', new Float32Array(6 * 128), false),
      seqF: eng16k.buffer('sf', 2 * 16),
      zOut: eng16k.buffer('zo', 4 * 128),
      rows: 4, n: 2, seqStride: 16, P: 128, dist,
    });
    const expectedLim1 = Math.fround(0.1 + ((3.0 - 0.1) * 1) / 3);
    assert.ok(zBinStep.pipeline.shader.code.includes(`var<private> _distLim: array<f32, 4>`));
    assert.ok(zBinStep.pipeline.shader.code.includes(`f32(${expectedLim1})`));
  }

  // #19: TokenBlocks.precomputeCond with dc=1152 (>1024, %128===0) and half=true avoids gemv overflow
  {
    const D = 128; const C = 1152; const H = 4;
    const dev = makeMockGpuDevice({ subgroups: true, f16: true });
    const eng = new Rfd4pEngine(dev);
    const w = {};
    addTokenLayer(w, 'nn.transformer_layers.0', { D, C, P: 0, H });
    const get = (k) => w[k].data;
    const opt = (k) => (w[k] ? w[k].data : null);
    const layer = uploadTokenLayer(eng, get, opt, 'nn.transformer_layers.0', true, C, { tokenDim: D, pairDim: 0 });
    const B = { s: eng.buffer('s', 2 * D), sN: eng.buffer('sN', 2 * D), sT: eng.buffer('sT', 2 * D) };
    const tb = new TokenBlocks(eng, 2, 'rms', B, 2, { tokenDim: D, nHeads: H });
    const steps = await tb.precomputeCond([layer], eng.buffer('c', 2 * C), eng.buffer('cond', 3 * 2 * 2 * D));
    assert.ok(steps.length >= 2);
  }

  // #10, #11, #12, #20, #21, #23: TrunkGpu pairCondDim !== C, minCondSlots reuse, pairVersion re-upload, simStep denom, extra dist disables fusion, GeneratorGpu distCfg fallback
  {
    const D = 128; const P = 128; const C = 128; const PC = 64; const H = 4; const T = 64; const lat = 8; const nTypes = 11;
    const w = {
      'nn.cond_factory.linear_out.weight': zero([C, 16]),
      'nn.transition_c_1.swish_linear.0.weight': zero([2 * 64, C]),
      'nn.transition_c_1.linear_out.weight': zero([C, 64]),
      'nn.transition_c_2.swish_linear.0.weight': zero([2 * 64, C]),
      'nn.transition_c_2.linear_out.weight': zero([C, 64]),
      'nn.init_repr_factory.linear_out.weight': zero([D, 3 + lat]),
      'nn.pair_repr_builder.init_repr_factory.linear_out.weight': zero([P, 20]),
      'nn.pair_repr_builder.init_repr_factory.ln_out.weight': zero([P]),
      'nn.pair_repr_builder.cond_factory.linear_out.weight': zero([PC, 5]), // odd inC=5 (#18) + PC=64 !== C=128 (#20)
      'nn.pair_repr_builder.cond_factory.ln_out.weight': zero([PC]),
      'nn.pair_repr_builder.adaln.norm_cond.weight': zero([PC]),
      'nn.pair_repr_builder.adaln.to_gamma.0.weight': zero([P, PC]),
      'nn.pair_repr_builder.adaln.to_beta.weight': zero([P, PC]),
      'nn.s_cycle_norm.weight': zero([D]), 'nn.s_cycle_proj.weight': zero([D, D]),
      'nn.z_cycle_norm.weight': zero([P]), 'nn.z_cycle_proj.weight': zero([P, P]),
      'nn.ca_linear.0.weight': zero([D]), 'nn.ca_linear.1.weight': zero([3, D]),
      'nn.local_latents_linear.0.weight': zero([D]), 'nn.local_latents_linear.1.weight': zero([lat, D]),
      'nn.sequence_readout.0.weight': zero([D]), 'nn.sequence_readout.1.weight': zero([nTypes, D]),
    };
    addTokenLayer(w, 'nn.transformer_layers.0', { D, C, P, H });
    addPairUpdate(w, 'nn.pair_update_layers.0', { D, P, TRI: T });

    const dev = makeMockGpuDevice({ subgroups: true, f16: true });
    const cfg = {
      token_dim: D, pair_repr_dim: P, dim_cond: C, pair_cond_factory_dim: PC, nheads: H, nlayers: 1, tri_mult_c: T,
      latent_z_dim: lat, n_residue_types: nTypes, norm_type: 'rmsnorm', pair_write: 'sum',
      feats_seq: ['xt_bb_ca', 'xt_local_latents'],
      feats_pair_repr: ['xt_bb_ca_pair_dists', 'x1_bb_pair_dists_nm'], // #23: second dist feature disables fusion
      xt_pair_dist_dim: 10,
      recycle: { enabled: true, conditioning_dim: 3 },
    };
    const trunk = new Rfd4pTrunkGpu(dev, w, cfg);
    assert.equal(trunk.pairCondDim, PC);
    assert.equal(trunk.w.pairCondLin.half, false); // odd inC=5 downgraded safely (#18)
    assert.equal(trunk.canFusePairDists, false); // #23

    const pairBuf = new Float32Array(4 * 20);
    pairBuf._pairVersion = 1;
    const f = {
      seq: new Float32Array(2 * (3 + lat)),
      cond0: new Float32Array(16),
      condCycles: [new Float32Array(16), new Float32Array(16), new Float32Array(16), new Float32Array(16)],
      pair: pairBuf,
      pairVersion: 1,
      pairCond: new Float32Array(5),
    };
    let pairWrites = 0;
    const origWrite = trunk.engine.write.bind(trunk.engine);
    trunk.engine.write = (buf, data) => {
      if (buf === trunk.buf?.pairF) pairWrites += 1;
      return origWrite(buf, data);
    };

    // #10: minCondSlots=4 allocates 4 slots; subsequent depth=2 call does not release activations
    await trunk.forward(2, f, 2, { minCondSlots: 4 });
    const seqFBuf = trunk.buf.seqF;
    assert.equal(trunk.condSlots, 4);
    assert.equal(pairWrites, 1);

    // #11: mutating pairBuf in place with bumped pairVersion re-uploads buf.pairF
    pairBuf[0] = 42;
    pairBuf._pairVersion = 2;
    f.pairVersion = 2;
    await trunk.forward(2, f, 4, { minCondSlots: 4 });
    assert.equal(trunk.buf.seqF, seqFBuf, 'condSlots reuse must not release activations mid-trajectory');
    assert.equal(pairWrites, 2, 'mutated cached pair buffer with bumped pairVersion must re-upload');

    // #12: simStepProgram uses (1.0 - t + 1e-5) for x_1 velocity conversion
    const simCode = trunk.simStepProgram.steps[0].pipeline.shader.code;
    assert.match(simCode, /\(raw - x_i\) \/ \(1\.0 - t \+ 1e-5\)/);

    // #21 & #23: GeneratorGpu falls back omitted xt_pair_dist_* to trunk.distCfg and includes x1_bb_pair_dists_nm
    const genSrc = fs.readFileSync('webgpu/rfd4p/generate.js', 'utf8');
    assert.match(genSrc, /nnCfg\.xt_pair_dist_dim \?\? this\.trunk\.distCfg\.dim/);
    assert.match(genSrc, /name === 'x1_bb_pair_dists_nm'/);
  }
});

test('Audit v2 regressions (core, WebGL2, WebGPU): jplanes/normFast, pairFeatures dist=0, shapeDim rank, step param precedence, sc t=1, pairDists dim=2, linear Split-K/rmsPre, bF16 vs FP32 B, normSource reduce barrier, sqDist3', async () => {
  const zero = (sh) => ({ data: new Float32Array(sh.reduce((a, b) => a * b, 1)), shape: sh });

  // v2-1a & v2-1b: WebGL2 _triMatmul cH=6 skips tri-gather4/jplanes, and _normFast with dim=4 disables packed output
  {
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL({}, { ctx });
    const a = ctx.tensor(4 * 6);
    const b = ctx.tensor(4 * 6);
    const out6 = gl._triMatmul(a, b, 2, 6, true);
    assert.equal(out6.jplanes, undefined);
    assert.ok(!ctx.calls.some((c) => c.name === 'tri-gather4'), 'cH=6 must not enter tri-gather4');
    assert.ok(ctx.calls.some((c) => c.name === 'tri-gather'), 'cH=6 must fall back to tri-gather');
    out6.free();

    const jp = { jplanes: [0, 1, 2, 3].map(() => ctx.tensor(2 * 1 * 4)), n: 2, Jq: 1 };
    const normOut = gl._normFast(jp, 4, 4, true, null, null, 1e-5, 'packed');
    assert.notEqual(normOut.half, 'packed', 'dim=4 (%8!==0) must not emit packed norm output');
    assert.ok(!ctx.calls.some((c) => c.name?.startsWith('normapply1-pk')), 'dim=4 must not use normapply1-pk');
    normOut.free();
    jp.jplanes.forEach((p) => p.free());
  }

  // v2-2: pairFeatures with non-distance features and dist.dim=0 does not throw; distance feature with dim=0 throws
  {
    const batch = { padding_mask: new Uint8Array([1, 1]), bond_mask: new Float32Array([0, 1, 1, 0]) };
    const pf = pairFeatures(batch, { n: 2, caNm: new Float32Array(6), feats: ['bond_mask'], dist: { dim: 0, min: 0, max: 0 } });
    assert.equal(pf.dim, 1);
    assert.deepEqual(Array.from(pf.data), [0, 1, 1, 0]);
    assert.throws(
      () => pairFeatures(batch, { n: 2, caNm: new Float32Array(6), feats: ['xt_bb_ca_pair_dists'], dist: { dim: 0, min: 0, max: 0 } }),
      /dist\.dim must be a positive integer/,
    );
  }

  // v2-3: shapeDim requires 2D rank so 1D tensor does not shadow explicit pair_repr_dim
  {
    const spec = resolveTrunkSpec(
      { token_dim: 16, nheads: 2, nlayers: 1, dim_cond: 8, pair_repr_dim: 4 },
      {
        'nn.init_repr_factory.linear_out.weight': { shape: [16, 10], data: new Float32Array(160) },
        'nn.pair_rep_factory.linear_out.weight': { shape: [24], data: new Float32Array(24) },
      },
    );
    assert.equal(spec.pairDim, 4);
  }

  // v2-4: step.output_parameterization overrides omitted model output_parameterization default ('v')
  {
    const n = 2;
    const batch = {
      padding_mask: new Uint8Array([1, 1]),
      coord_cond_mask: new Uint8Array([0, 0]),
      is_in_context_conditioning: new Uint8Array([0, 0]),
      supports_local_latent: new Uint8Array([1, 1]),
      token_type: new Int32Array([0, 0]),
      condition_sequence_1_residue: new Int32Array([0, 0]),
      atom37_mask: new Uint8Array(n * 37).fill(1),
      molecule_iid: new Int32Array([0, 0]),
      coords_nm: new Float32Array(n * 3),
    };
    const cfg = {
      nn: {
        token_dim: 16, nheads: 2, nlayers: 1, dim_cond: 8, pair_repr_dim: 0, latent_z_dim: 4,
        n_residue_types: 5, feats_seq: ['xt_bb_ca', 'xt_local_latents'], feats_cond_seq: ['time_emb_bb_ca'],
        t_emb_dim: 8, sequence_readout: false, recycle: false,
      },
      autoencoder_config: { nn_ae: { decoder: {} } },
    };
    const fakeV = new Float32Array([1.5, -2.0, 0.5, 3.0, 1.0, -1.5]);
    const fakeLat = new Float32Array(n * 4).fill(2.5);
    let stepX1 = null;
    const out = await generateRfd4pCpu(batch, {}, cfg, {
      sampling: {
        nsteps: 1,
        bb_ca: {
          schedule: { mode: 'uniform', p: 1, tail_steps: 0, tail_step_multiplier: 1 },
          gt: { mode: 'ode', p: 1, clamp_val: null },
          step: { sampling_mode: 'vf', output_parameterization: 'x_1' },
        },
        local_latents: {
          schedule: { mode: 'uniform', p: 1, tail_steps: 0, tail_step_multiplier: 1 },
          gt: { mode: 'ode', p: 1, clamp_val: null },
          step: { sampling_mode: 'vf', output_parameterization: 'x_1' },
        },
      },
      recycle: 1,
      rng: seededRng(1),
      onStep: ({ x1 }) => { stepX1 = { bb_ca: Float32Array.from(x1.bb_ca), local_latents: Float32Array.from(x1.local_latents) }; },
      kernels: {
        forwardTrunk: async () => ({ bb_ca: Float32Array.from(fakeV), local_latents: Float32Array.from(fakeLat), logits: null }),
        decode: async () => ({
          coorsNm: new Float32Array(n * 111),
          residueType: new Int32Array(n),
          emitMask: new Uint8Array([1, 1]),
          atomMask: new Uint8Array(n * 37),
        }),
      },
    });
    assert.ok(stepX1);
    for (let i = 0; i < fakeV.length; i += 1) {
      assert.equal(stepX1.bb_ca[i], fakeV[i], `step.output_parameterization='x_1' must set x1=v at idx ${i}`);
      assert.ok(Math.abs(out.x.bb_ca[i] - fakeV[i]) < 1e-4, `step.output_parameterization='x_1' must advance x toward v at idx ${i}`);
    }
    const genSrc = fs.readFileSync('webgpu/rfd4p/generate.js', 'utf8');
    assert.match(genSrc, /bbParam === this\.trunk\.spec\.outputParameterization\.bb_ca/);
    assert.match(genSrc, /sched\[dm\]\.step\?\.output_parameterization \?\? this\.trunk\.spec\.outputParameterization\[dm\]/);
  }

  // v2-5: sc and vf_tsr modes remain finite when float32 t rounds to 1 on 60-step log p=8 schedule
  {
    const ts = scheduleTsrSafe({ mode: 'log', p: 8, tail_steps: 10, tail_step_multiplier: 2 }, 60);
    assert.equal(Math.fround(ts[53]), 1, 'sanity: log p=8 rounds to float32 1.0 before step 60');
    const emit = new Uint8Array([1, 1]);
    for (const stepCfg of [
      { sampling_mode: 'sc', sc_scale_score: 0, sc_scale_noise: 1, t_lim_ode: 1.0, t_lim_ode_below: 0.0 },
      { sampling_mode: 'sc', sc_scale_score: 1, sc_scale_noise: 1, t_lim_ode: 0.95, t_lim_ode_below: 0.02 },
      { sampling_mode: 'vf_tsr', tsr_k: 16, tsr_sigma: 3, t_lim_ode: 0.95, t_lim_ode_below: 0.02 },
    ]) {
      const gt = noiseSchedule(ts, { mode: '1/t', p: 1, clamp_val: null }, stepCfg);
      const x = new Float32Array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6]);
      const v = new Float32Array([0.2, 0.1, -0.1, 0.3, -0.2, 0.4]);
      const rng = seededRng(7);
      for (let s = 0; s < 60; s += 1) {
        const x1 = simulationStep({ x, v, t: Math.fround(ts[s]), dt: ts[s + 1] - ts[s], gt: gt[s], emit, dim: 3, step: stepCfg, rng });
        assert.ok(x.every(Number.isFinite), `${stepCfg.sampling_mode} step ${s} produced non-finite x`);
        assert.ok(x1.every(Number.isFinite), `${stepCfg.sampling_mode} step ${s} produced non-finite x1`);
      }
    }
  }

  // v2-6: WebGL2 _pairDists handles pd.dim === 2 (limits[0] === pd.min, not NaN) and pd.dim === 1 (uNL === 0)
  {
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL({ 'nn.pair_repr_builder.init_repr_factory.linear_out.weight': t([8, 4]) }, { ctx });
    const out2 = gl._pairDists(
      ctx.tensor(4 * 8), 2, 8, { offset: 0, dim: 2, min: 0.5, max: 3.0, caNm: new Float32Array(6) },
      ctx.tensor(2), 'nn.pair_repr_builder.init_repr_factory.linear_out.weight',
    );
    const call2 = ctx.calls.findLast((c) => c.name === 'pairdist');
    assert.equal(call2.ints.uNL, 1);
    assert.equal(call2.inputs.LIM.data[0], 0.5);
    out2.free();

    const out1 = gl._pairDists(
      ctx.tensor(4 * 8), 2, 8, { offset: 0, dim: 1, min: 0.5, max: 3.0, caNm: new Float32Array(6) },
      ctx.tensor(2), 'nn.pair_repr_builder.init_repr_factory.linear_out.weight',
    );
    const call1 = ctx.calls.findLast((c) => c.name === 'pairdist');
    assert.equal(call1.ints.uNL, 0);
    assert.ok(call1.inputs.LIM.data.length >= 1 && Number.isFinite(call1.inputs.LIM.data[0]));
    out1.free();
  }

  // v2-7a, v2-8, v2-9, v2-10: WebGPU engine fixes
  {
    const dev = makeMockGpuDevice({ subgroups: true, f16: true });
    const eng = new Rfd4pEngine(dev);

    // v2-7a: linear with inNorm='rmsPre' and Split-K shape (inC=768, outC=768, rows=1) must NOT drop inNorm via Split-K
    const stepRms = await eng.linear({
      x: eng.buffer('rx', 768),
      w: eng.weight('rw', new Float32Array(768 * 768), true),
      y: eng.buffer('ry', 768),
      rows: 1, inC: 768, outC: 768,
      inNorm: 'rmsPre',
      inNormW: eng.weight('rnw', new Float32Array(768), false),
    });
    assert.equal(stepRms.steps, undefined, 'inNorm=rmsPre must not take Split-K multi-step path');
    assert.match(stepRms.pipeline.label, /gemv-m1-k768-rmsPre/);

    // v2-8: aF16=true with FP32 weight (odd inC=769 -> mat() passes half=false; odd total length also yields half=false)
    const oddL2 = eng.weight('oddL2', new Float32Array(128 * 769), false);
    assert.equal(oddL2.half, false);
    assert.equal(eng.weight('oddTotal', new Float32Array(127 * 769), true).half, false);
    const stepBig = await eng.linear({
      x: eng.buffer('bx', 64 * 769), w: oddL2, y: eng.buffer('by', 64 * 128),
      rows: 64, inC: 769, outC: 128, aF16: true, cF16: true,
    });
    assert.match(stepBig.pipeline.shader.code, /@binding\(1\) var<storage, read> a: array<f16>/);
    assert.match(stepBig.pipeline.shader.code, /@binding\(2\) var<storage, read> b: array<f32>/);

    const stepSmall = await eng.linear({
      x: eng.buffer('sx', 16 * 769), w: oddL2, y: eng.buffer('sy', 16 * 128),
      rows: 16, inC: 769, outC: 128, aF16: true, cF16: true,
    });
    assert.match(stepSmall.pipeline.shader.code, /@binding\(1\) var<storage, read> a: array<f16>/);
    assert.match(stepSmall.pipeline.shader.code, /@binding\(2\) var<storage, read> b: array<f32>/);

    // Submat path with f16=true, aF16=true, and FP32 weight (half=false) must also declare b: array<f32>
    const devSm = makeMockGpuDevice({ subgroups: true, f16: true, submat: true });
    const engSm = new Rfd4pEngine(devSm);
    const fp32W = engSm.weight('fp32W', new Float32Array(128 * 128), false);
    const stepSm = await engSm.gemm({
      m: 64, n: 128, k: 128, f16: true, aF16: true, cF16: true,
      a: engSm.buffer('sma', 64 * 128), b: fp32W, c: engSm.buffer('smc', 64 * 128),
      A: { m: 128, k: 1 }, B: { n: 128, k: 1 }, C: { m: 128, n: 1 },
    });
    assert.match(stepSm.pipeline.shader.code, /@binding\(2\) var<storage, read> b: array<f32>/);

    // Activation buffer B (half === undefined) with aF16=true keeps f16 / u32 packed reads
    const actB = eng.buffer('actB', 64 * 64);
    const stepAct = await eng.gemm({
      m: 64, n: 64, k: 64, f16: true, aF16: true, cF16: true,
      a: eng.buffer('actA', 64 * 64), b: actB, c: eng.buffer('actC', 64 * 64),
      A: { m: 64, k: 1 }, B: { n: 64, k: 1 }, C: { m: 64, n: 1 },
    });
    assert.match(stepAct.pipeline.shader.code, /@binding\(2\) var<storage, read> b: array<(u32|vec4<u32>|f16)>/);

    // v2-9: normSource reduce() has two workgroupBarrier() calls to prevent WAR race on red[]
    const normStep = await eng.norm({
      type: 'rms', x: eng.buffer('nx', 4 * 100), y: eng.buffer('ny', 4 * 100),
      rows: 4, width: 100, w: eng.weight('nw', new Float32Array(100), false), preNorm: true,
    });
    const reduceBody = normStep.pipeline.shader.code.match(/fn reduce\([\s\S]*?\n\}/)?.[0] ?? '';
    assert.equal((reduceBody.match(/workgroupBarrier\(\)/g) ?? []).length, 2, 'reduce() must synchronize after reading red[]');

    // v2-10: pairToBias (zInitAda) and zInitBinAdd (both P%128===0 and P%128!==0) use exact binary64 pairDist3, and dim=1 is valid WGSL
    for (const P of [128, 100]) {
      const zbs = await eng.zInitBinAdd({
        zStatic: eng.buffer(`zs${P}`, 4 * P), wLnBins: eng.weight(`wb${P}`, new Float32Array(28 * P), false),
        seqF: eng.buffer(`sf${P}`, 2 * 16), zOut: eng.buffer(`zo${P}`, 4 * P),
        rows: 4, n: 2, seqStride: 16, P, dist: { min: 0, max: 1, dim: 27 },
      });
      assert.match(zbs.pipeline.shader.code, /fn pairDist3\(/);
      assert.match(zbs.pipeline.shader.code, /pairDist3\(seqF\[ri\], seqF\[ri \+ 1u\], seqF\[ri \+ 2u\], seqF\[rj\], seqF\[rj \+ 1u\], seqF\[rj \+ 2u\]\)/);
    }
    const zb1 = await eng.zInitBinAdd({
      zStatic: eng.buffer('zs1', 4 * 128), wLnBins: eng.weight('wb1', new Float32Array(2 * 128), false),
      seqF: eng.buffer('sf1', 2 * 16), zOut: eng.buffer('zo1', 4 * 128),
      rows: 4, n: 2, seqStride: 16, P: 128, dist: { min: 0, max: 1, dim: 1 },
    });
    assert.doesNotMatch(zb1.pipeline.shader.code, /array<f32, 0>/);
    const p2b = await eng.pairToBias({
      z: eng.buffer('pz', 4 * 128), wBias: eng.weight('pwb', new Float32Array(4 * 128), true),
      bias: eng.buffer('pb', 4 * 4), rows: 4, nn: 4, P: 128, H: 4, dist: { min: 0, max: 1, dim: 27 },
      zInitAda: {
        wLnBins: eng.weight('pwl', new Float32Array(28 * 128), false),
        gb: eng.buffer('pgb', 256), zStatic: eng.buffer('pzs', 4 * 128), seqF: eng.buffer('psf', 2 * 16), n: 2, seqStride: 16,
      },
    });
    assert.match(p2b.pipeline.shader.code, /fn pairDist3\(/);
    assert.match(p2b.pipeline.shader.code, /pairDist3\(seqF\[ri_0\], seqF\[ri_0 \+ 1u\], seqF\[ri_0 \+ 2u\], seqF\[rj_0\], seqF\[rj_0 \+ 1u\], seqF\[rj_0 \+ 2u\]\)/);
  }

  // v2-7b: TrunkGpu with PC=128 and odd P=127 (2*P=254, not %4===0) builds cleanly without throwing on inNorm='rmsPre'
  {
    const D = 128; const P = 127; const C = 128; const PC = 128; const H = 4; const lat = 8; const nTypes = 5;
    const w = {
      'nn.cond_factory.linear_out.weight': zero([C, 16]),
      'nn.transition_c_1.swish_linear.0.weight': zero([2 * 64, C]),
      'nn.transition_c_1.linear_out.weight': zero([C, 64]),
      'nn.transition_c_2.swish_linear.0.weight': zero([2 * 64, C]),
      'nn.transition_c_2.linear_out.weight': zero([C, 64]),
      'nn.init_repr_factory.linear_out.weight': zero([D, 3 + lat]),
      'nn.pair_repr_builder.init_repr_factory.linear_out.weight': zero([P, 8]),
      'nn.pair_repr_builder.init_repr_factory.ln_out.weight': zero([P]),
      'nn.pair_repr_builder.cond_factory.linear_out.weight': zero([PC, 4]),
      'nn.pair_repr_builder.cond_factory.ln_out.weight': zero([PC]),
      'nn.pair_repr_builder.adaln.norm_cond.weight': zero([PC]),
      'nn.pair_repr_builder.adaln.to_gamma.0.weight': zero([P, PC]),
      'nn.pair_repr_builder.adaln.to_beta.weight': zero([P, PC]),
      'nn.ca_linear.0.weight': zero([D]), 'nn.ca_linear.1.weight': zero([3, D]),
      'nn.local_latents_linear.0.weight': zero([D]), 'nn.local_latents_linear.1.weight': zero([lat, D]),
      'nn.sequence_readout.0.weight': zero([D]), 'nn.sequence_readout.1.weight': zero([nTypes, D]),
    };
    addTokenLayer(w, 'nn.transformer_layers.0', { D, C, P, H });
    const dev = makeMockGpuDevice({ subgroups: true, f16: true });
    const trunk = new Rfd4pTrunkGpu(dev, w, {
      token_dim: D, pair_repr_dim: P, dim_cond: C, pair_cond_factory_dim: PC, nheads: H, nlayers: 1,
      latent_z_dim: lat, n_residue_types: nTypes, norm_type: 'rmsnorm', recycle: false,
      feats_seq: ['xt_bb_ca', 'xt_local_latents'], feats_pair_repr: ['bond_mask'],
    });
    await trunk.forward(2, {
      seq: new Float32Array(2 * (3 + lat)),
      cond0: new Float32Array(16),
      pair: new Float32Array(4 * 8),
      pairCond: new Float32Array(4),
    }, 1);
  }
});

test('Audit v3/v4 regressions: WebGL2 noTriMM cH%4!==0 numerical contraction, simulationStep precedence, 2-row GEMV rmsPre + gate, exact binary64 pairDist3', async () => {
  const zero = (sh) => ({ data: new Float32Array(sh.reduce((a, b) => a * b, 1)), shape: sh });

  // v3-1 / v4-1: WebGL2 noTriMM=true with cH=6 (%4!==0) uses scalar tri-s-* and evaluates exact outgoing & incoming contractions
  {
    const n = 3; const cZ = 6; const cH = 6; const pfx = 'tri';
    const weights = {
      [`${pfx}.layer_norm_in.weight`]: zero([cZ]),
      [`${pfx}.layer_norm_in.bias`]: zero([cZ]),
      [`${pfx}.linear_a_p.weight`]: zero([cH, cZ]),
      [`${pfx}.linear_a_p.bias`]: zero([cH]),
      [`${pfx}.linear_a_g.weight`]: zero([cH, cZ]),
      [`${pfx}.linear_a_g.bias`]: zero([cH]),
      [`${pfx}.linear_b_p.weight`]: zero([cH, cZ]),
      [`${pfx}.linear_b_p.bias`]: zero([cH]),
      [`${pfx}.linear_b_g.weight`]: zero([cH, cZ]),
      [`${pfx}.linear_b_g.bias`]: zero([cH]),
      [`${pfx}.layer_norm_out.weight`]: zero([cH]),
      [`${pfx}.layer_norm_out.bias`]: zero([cH]),
      [`${pfx}.linear_z.weight`]: zero([cZ, cH]),
      [`${pfx}.linear_z.bias`]: zero([cZ]),
      [`${pfx}.linear_g.weight`]: zero([cZ, cZ]),
      [`${pfx}.linear_g.bias`]: zero([cZ]),
    };
    const ctx = makeMockGLContext();
    const gl = new Rfd4pModelGL(weights, { ctx });
    gl.noTriMM = true;
    const z = ctx.tensor(n * n * cZ);
    const pm = ctx.tensor(n * n);
    const outOut = gl.triMul(z, pm, n, cZ, cH, 'outgoing', pfx);
    const outIn = gl.triMul(z, pm, n, cZ, cH, 'incoming', pfx);
    const callOut = ctx.calls.find((c) => c.name === 'tri-s-out');
    const callIn = ctx.calls.find((c) => c.name === 'tri-s-in');
    assert.ok(callOut, 'noTriMM cH=6 outgoing must use tri-s-out');
    assert.ok(callIn, 'noTriMM cH=6 incoming must use tri-s-in');
    assert.ok(!ctx.calls.some((c) => c.name === 'tri2-out' || c.name === 'tri2-in'), 'noTriMM cH=6 must not use tri2-*');

    // Numerically evaluate the emitted GLSL bodies of tri-s-out and tri-s-in on asymmetric A, B
    const evalTriGlsl = (call, A, B) => {
      const bodyMatch = call.pre.match(/float triEl\(int e\)\s*\{([\s\S]*)\}\s*$/);
      assert.ok(bodyMatch, `unexpected GLSL body for ${call.name}`);
      const jsBody = bodyMatch[1]
        .replace(/\bint\s+(\w+)\s*=\s*([^;]+)\/\s*([^;]+);/g, 'let $1 = Math.trunc(($2) / ($3));')
        .replace(/\b(int|float)\s+/g, 'let ');
      const fn = new Function('e', 'A', 'B', 'uN', 'uC', 'el', jsBody);
      const el = (arr, idx) => {
        assert.ok(idx >= 0 && idx < arr.length, `${call.name} out-of-bounds index ${idx}`);
        return arr[idx];
      };
      const res = new Float32Array(call.size);
      for (let e = 0; e < call.size; e += 1) {
        res[e] = Math.fround(fn(e, A, B, call.ints.uN, call.ints.uC, el));
      }
      return res;
    };
    const A = new Float32Array(n * n * cH);
    const B = new Float32Array(n * n * cH);
    for (let i = 0; i < A.length; i += 1) {
      A[i] = Math.fround(((i * 7 + 3) % 19 - 9) * 0.13);
      B[i] = Math.fround(((i * 11 + 5) % 23 - 11) * 0.11);
    }
    const glslOut = evalTriGlsl(callOut, A, B);
    const glslIn = evalTriGlsl(callIn, A, B);
    const refOut = new Float32Array(n * n * cH);
    const refIn = new Float32Array(n * n * cH);
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j < n; j += 1) {
        for (let ch = 0; ch < cH; ch += 1) {
          let so = 0; let si = 0;
          for (let k = 0; k < n; k += 1) {
            so += A[(i * n + k) * cH + ch] * B[(j * n + k) * cH + ch];
            si += A[(k * n + i) * cH + ch] * B[(k * n + j) * cH + ch];
          }
          refOut[(i * n + j) * cH + ch] = so;
          refIn[(i * n + j) * cH + ch] = si;
        }
      }
    }
    let maxErrOut = 0; let maxErrIn = 0; let maxOutVsIn = 0;
    for (let i = 0; i < refOut.length; i += 1) {
      maxErrOut = Math.max(maxErrOut, Math.abs(glslOut[i] - refOut[i]));
      maxErrIn = Math.max(maxErrIn, Math.abs(glslIn[i] - refIn[i]));
      maxOutVsIn = Math.max(maxOutVsIn, Math.abs(refOut[i] - refIn[i]));
    }
    assert.ok(maxOutVsIn > 0.5, 'test inputs must distinguish outgoing from incoming');
    assert.ok(maxErrOut < 1e-5, `tri-s-out maxErr=${maxErrOut}`);
    assert.ok(maxErrIn < 1e-5, `tri-s-in maxErr=${maxErrIn}`);
    outOut.free(); outIn.free(); z.free(); pm.free();
  }

  // v3-2: Direct simulationStep gives step.output_parameterization precedence over fallback output_parameterization
  {
    const x = new Float32Array([2, 2, 2]);
    const v = new Float32Array([4, 4, 4]);
    const x1 = simulationStep({
      x, v, t: 0.001, dt: 0.1, gt: 0, emit: new Uint8Array([1]), dim: 3,
      step: { sampling_mode: 'vf', output_parameterization: 'x_1' },
      rng: seededRng(1),
      output_parameterization: 'v',
    });
    assert.deepEqual(Array.from(x1), [4, 4, 4]);
  }

  // v3-3 & v4-2: WebGPU 2-row GEMV with inNorm='rmsPre' normalizes both rows, and composes cleanly with gate
  {
    const dev = makeMockGpuDevice({ subgroups: true, f16: true });
    const eng = new Rfd4pEngine(dev);
    const nw = eng.weight('nw', new Float32Array(768), false);
    const step = await eng.linear({
      x: eng.buffer('x', 2 * 768),
      w: eng.weight('w', new Float32Array(384 * 768), true),
      y: eng.buffer('y', 2 * 384),
      rows: 2, inC: 768, outC: 384,
      inNorm: 'rmsPre',
      inNormW: nw,
    });
    assert.equal(step.pipeline.label, 'rfd4p.gemv-m2-k768-rmsPre');
    const code = step.pipeline.shader.code;
    assert.match(code, /@binding\(5\) var<storage, read> wNorm: array<vec4<f32>>;/);
    assert.match(code, /a0_0 = a0_0 \* inv0 \* wNorm\[lane \+ 0u\]/);
    assert.match(code, /a1_0 = a1_0 \* inv1 \* wNorm\[lane \+ 0u\]/);
    assert.match(code, /a1_0 \*= inv3;/);

    // rmsPre + gate: { sc, addOnly: true } declares & binds both gsc (@binding 5) and wNorm (@binding 6)
    const sc = eng.buffer('sc', 2 * 384);
    for (const rows of [1, 2]) {
      const gStep = await eng.linear({
        x: eng.buffer(`gx${rows}`, rows * 768),
        w: eng.weight(`gw${rows}`, new Float32Array(384 * 768), true),
        y: eng.buffer(`gy${rows}`, rows * 384),
        rows, inC: 768, outC: 384,
        inNorm: 'rmsPre',
        inNormW: nw,
        gate: { sc, addOnly: true },
      });
      assert.equal(gStep.pipeline.label, `rfd4p.gemv-m${rows}-k768-rmsPre-ga`);
      const gCode = gStep.pipeline.shader.code;
      assert.match(gCode, /@binding\(5\) var<storage, read> gsc: array<vec4<f32>>;/);
      assert.match(gCode, /@binding\(6\) var<storage, read> wNorm: array<vec4<f32>>;/);
      const b5 = gStep.bindGroup.entries.find((e) => e.binding === 5);
      const b6 = gStep.bindGroup.entries.find((e) => e.binding === 6);
      assert.equal(b5?.resource?.buffer, sc);
      assert.equal(b6?.resource?.buffer, nw);
    }

    // v3-4 / v4-3: WebGPU pairDist3 uses exact binary64 integer emulation (no fma, no f32 pre-subtraction)
    for (const P of [127, 128]) {
      const zbs = await eng.zInitBinAdd({
        zStatic: eng.buffer(`zs${P}`, 4 * P), wLnBins: eng.weight(`wb${P}`, new Float32Array(28 * P), false),
        seqF: eng.buffer(`sf${P}`, 2 * 16), zOut: eng.buffer(`zo${P}`, 4 * P),
        rows: 4, n: 2, seqStride: 16, P, dist: { min: 0, max: 1, dim: 27 },
      });
      const zCode = zbs.pipeline.shader.code;
      assert.doesNotMatch(zCode, /\bfma\(/, 'pairDist3 must not rely on hardware fma');
      assert.doesNotMatch(zCode, /seqF\[ri\] - seqF\[rj\]/, 'coordinates must be subtracted in binary64, not f32');
      assert.match(zCode, /fn _f32ToF64\(/);
      assert.match(zCode, /fn _f64Sub\(/);
      assert.match(zCode, /fn _f64Sq\(/);
      assert.match(zCode, /fn _f64Add\(/);
      assert.match(zCode, /fn _f64ToF32Bits\(/);
      assert.match(zCode, /fn _f32SqrtExact\(/);
      assert.match(zCode, /fn pairDist3\(/);
    }
    // Verify all 4 boundary distance-bin counterexamples on CPU pairFeatures ({min:0, max:1, dim:27})
    const u2f = (bits) => {
      const u = new Uint32Array([bits >>> 0]);
      return new Float32Array(u.buffer)[0];
    };
    const distCases = [
      [[0, 0, 0], [0.00005, 0.2, 0], 5],
      [[0, 0, 0], [u2f(0x3e4ccccd), u2f(0x3877af59), u2f(0x3680004d)], 6],
      [[0, 0, 0], [2 ** -75, 2 ** -75, 2 ** -75], 1],
      [[Math.fround(0.2), 0, 0], [-(2 ** -27), 0, 0], 5],
    ];
    for (const [p0, p1, expectedBin] of distCases) {
      const pf = pairFeatures(
        { padding_mask: new Uint8Array([1, 1]) },
        { n: 2, caNm: new Float32Array([...p0, ...p1]), feats: ['xt_bb_ca_pair_dists'], dist: { min: 0, max: 1, dim: 27 } },
      );
      let gotBin = -1;
      for (let b = 0; b < 27; b += 1) if (pf.data[1 * 27 + b] === 1) gotBin = b;
      assert.equal(gotBin, expectedBin);
    }
  }
});
