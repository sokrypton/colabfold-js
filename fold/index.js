/**
 * colabfold-js's page API: everything a page needs to fold a structure and read the answer, in one place.
 *
 * LocalFold's page (app/) imports colabfold-js through this file and webgpu/index.js (the kernels) only - its
 * test/web-entry-points.test.js holds it to that - so anything under shared/, cpu/, webgpu/, webgl/ and fold/ can
 * move without a change on the page's side, as long as this file still exports the same names. A page that needs
 * a name not here adds it here, in colabfold-js, and that is the decision to make it public.
 *
 * Every module below is loaded with this one, as the page loaded each of them statically before; nothing here is
 * lazy, and a module a page should load on demand does not belong in this list.
 */

// Choosing and loading a model, and the device
export { isAbortError, throwIfAborted } from "../webgpu/runtime/abort.js";
export { GpuMemoryBudgetError, memorySnapshot, memoryTotals, setMemoryBudget } from "../webgpu/runtime/device-memory.js";
export { GpuBufferAllocator } from "../webgpu/runtime/allocator.js";
export { currentDevice, foldBackend, getDevice, loadModel, releaseModel } from "./model.js";
export { releaseAllWeights } from "../webgpu/runtime/resident.js";
export { RuntimeEstimator } from "../webgpu/runtime/cost-model.js";

// The drivers, one per family
export { AlphaFoldWebGl2, releaseAf2WebGl2 } from "./af2/webgl2.js";
export { foldBioemu2WebGl2 } from "./bioemu2/webgl2.js";
export {
  AF3_COUNTS, af3SequenceProblem, alphaCarbons, fittedPdb, foldAf3,
  loadAf3Weights, preloadWebGl2Weights, releaseWebGl2Weights, toPoints, warmAf3Pipelines,
} from "./af3/model.js";
export {
  ESMFOLD2_COUNTS, ESMFOLD2_SAMPLER_MODE, actualSteps, esmfold2StepsFor, languageModelRunner,
  loadEsmfold2Weights,
} from "./esmfold2/model.js";
export {
  BIOEMU2_COUNTS, BIOEMU2_DEFAULT_STEPS, bioemu2ContactsFromRows, bioemu2Features, bioemu2Network,
  bioemu2ViewerTokens, loadBioemu2Weights, releaseBioemu2, x0FromPdb,
} from "./bioemu2/model.js";
export { bioemu2DeclaredBonds } from "../shared/bioemu2/featurise.js";
export {
  alignSequentially, ensembleContacts, ensemblePca, orderAlongPc1, representativeAtoms,
  representativeWeights,
} from "./bioemu2/ensemble.js";

// What a fold is asked: entity rows, sequences, jobs, templates, alignments and the search
export { colabFoldChainTexts, colabFoldComplexProblem } from "../shared/af3/featurise/colabfold-a3m.js";
export { blankChainColumns, foldsAsSingleSequence, parseA3m } from "../shared/input/a3m.js";
export { mergeJobAlignments } from "../shared/input/chains.js";
export {
  expandSearchedChains, fetchMmseqs2Templates, generateMmseqs2ComplexMsa, generateMmseqs2Msa, mergeSearchedChains,
  planSearchReuse, searchCacheEntry, singleSequenceA3m,
} from "../shared/input/mmseqs2-api.js";
export { cleanSequence, cleanSequenceMap, complexSequenceProblem, extractFastaHeader } from "./input/sequence.js";
export {
  COMMON_IONS, COMMON_LIGANDS, COMMON_MODIFICATIONS, DEFAULT_CONSTRAINT_DISTANCE, ENTITY_LABELS,
  ENTITY_TYPES, MENU_CODES, MSA_KINDS, POLYMER_TYPES, TEMPLATE_KINDS,
  entitiesFromText, entitiesProblem, entityProblem, expandEntities, foldModificationRows,
  modificationRows, newEntity, bondSeparator, parseBond, parseContact, parseCrosslink,
  parseModification, parsePocket, rowChains, templateAsked, templateKind,
  templateProblem,
} from "./input/entities.js";
export { jobFromJson, jobInputJson } from "./input/job-json.js";
export {
  buildTemplate, describeCoverage, fetchStructure, mergeAtom37Templates, padUntemplatedChains,
  parseSource, structureChains,
} from "./input/template-source.js";
export { IMPOSSIBLE_FOLD, isImpossibleFold } from "./input/impossible-fold.js";
export { gunzip } from "../shared/input/inflate.js";

// What a fold returns: results, archives, superposition
export { weightedRigidAlign } from "../cpu/af3/diffusion/rigid-align.js";
export { correspondence } from "./output/align.js";
export { superposeOnto } from "./output/morph.js";
export { superposePdbOnto } from "./output/pdb-superpose.js";
export {
  CHAIN_IDS, confidenceJson, contactMapFor, matrixForViewer, modifiedPositions,
  paeMatrix, predictionToPdb, safeJobName, viewerTokens,
} from "./output/prediction-results.js";
export {
  SINGLE_SEQUENCE_ORIGIN, buildFoldArchive, ensemblePdb, msasFromArchive, templatesFromArchive,
  tokenLayoutFrom,
} from "./output/fold-archive.js";
export { looksLikeZip, readZip, writeZip } from "./output/zip.js";

// Checking a design by refolding it (rfd4-proteina's refold panel): fold a designed structure with an AF3-lineage model,
// keep the chains the design kept as templates, and say how far the refold lands from the design
export { FOLDERS, refoldDesign } from "./design/validate-design.js";
export { foldInputFromPdb, keptTemplates, refoldOverlay } from "../cpu/design/refold.js";
export { describeValidation, selfConsistency } from "../cpu/design/validate.js";

// The registry and chemistry the page reads
export { planRecycleReuse } from "../shared/af2/model/recycle-convergence.js";
export { spreadOverAtoms, toDensePositions } from "../shared/esmfold2/featurise.js";
export { alphaCarbonSpacings, bioemu2Pdb } from "../shared/bioemu2/structure.js";
export { BioEmu2Graph } from "../shared/bioemu2/graph.js";
export { checkPhysicality } from "../shared/bioemu2/physicality.js";
export { chainGeometryOf, chainGeometryVerdict } from "../shared/af3/chain-geometry.js";
export { ccdUrl, parseCcdComponent } from "../shared/af3/featurise/ccd-component.js";
export { CROSSLINKERS, CROSSLINKER_COMPONENTS } from "../shared/chem/crosslinkers.js";
export { smilesComponent } from "../shared/chem/component.js";
export {
  AF3_FAMILIES, ALL_ATOM_FAMILIES, BIOEMU2_FAMILIES, MODELS_WITHOUT_CONFIDENCE, MODEL_BUNDLES,
  NATIVE_AF3_FAMILIES, SINGLE_SEQUENCE_FAMILIES, WEBGL2_FAMILIES, graphFamily,
} from "../shared/bundles/manifests/index.js";
export { THREE_LETTER } from "../shared/af3/structure/pdb.js";

// Model internals the page still calls directly (the WebGPU fold entry points)
export { AlphaFoldMonomerGpu } from "../webgpu/af2/model/monomer.js";
export { AlphaFoldUnifiedGpu } from "../webgpu/af2/multimer/model.js";
export { SAMPLER_PRESETS, foldEsmfold2 } from "../webgpu/esmfold2/fold.js";
export { toPdb } from "../webgpu/af3/fold.js";
export { BIOEMU2_MAX_BATCH, bioemu2Batches, foldBioemu2 } from "../webgpu/bioemu2/fold.js";
