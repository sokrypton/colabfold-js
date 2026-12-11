# colabfold-js

Protein structure prediction in the browser: the WebGPU and WebGL2 kernels, CPU references, featurisers and model
drivers behind [LocalFold](https://localfold.org), as a library. AlphaFold 2 and its multimer, AlphaFold 3 and the
models built on it (Boltz-2, Protenix-2, IntelliFold-2, RoseTTAFold3, OpenDDE, OpenBind-0), ESMFold2 and BioEmu2,
from a job JSON to a structure with its confidence, in a browser tab.

| Folder | What it is |
|---|---|
| `shared/` | input readers (FASTA, A3M, mmCIF, AlphaFold 3 job JSON), chemistry (SMILES, conformers), featurisers, the model registry and weight bundles, dialects |
| `cpu/` | the CPU references each kernel is checked against |
| `webgpu/` | the WebGPU kernels, runtime and models |
| `webgl/` | the WebGL2 path, for browsers without WebGPU |
| `fold/` | the drivers: `af3/`, `af2/`, `esmfold2/`, `bioemu2/` fold a job with a model family; `input/` reads entity rows, sequences, job JSON and templates; `output/` writes PDBs, confidence JSON and the result archive; `model.js` picks the family and backend |
| `tools/`, `test/` | the GPU harness (`tools/gpu-chrome.mjs`), the checkers held to each model's reference, the benchmarks, and the tests |

## The entry points

A page uses three files and nothing deeper (they are `package.json`'s `exports`):

| Import | What it is |
|---|---|
| `fold/index.js` (`.`) | the page API: load a model, fold a job, read the result - every name LocalFold's page uses |
| `webgpu/index.js` (`./kernels`) | the WebGPU kernels and runtime, for using a kernel on its own |
| `fold/rfd4p/index.js` (`./rfd4p`) | RFD4-Proteina: load its weights, build a design batch from a spec or a structure, generate on WebGPU, WebGL2 or the CPU |
| `webgpu/node.js` (`./node`) | a Dawn device in node, with the f16 and subgroup-matrix toggles set |

Behind them, everything reorganises freely; LocalFold's `test/js-entry-points.test.js` fails if its page imports
past them. A page that needs another name adds it to `fold/index.js` here.

Used by:

- [sokrypton/localfold](https://github.com/sokrypton/localfold), the web page and its server, which mounts this repository as the submodule `js/`;
- [sokrypton/rfd4-proteina-webgpu](https://github.com/sokrypton/rfd4-proteina-webgpu), the design page, likewise.

The native ports of the same models are [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) and
[colabfold-metal](https://github.com/sokrypton/colabfold-metal); their featurisers
([colabfold-cpp](https://github.com/sokrypton/colabfold-cpp)) are held byte for byte to the JavaScript featuriser here.

## Running

```
npm test                                          # the CPU suite
node tools/gpu-chrome.mjs tools/gpu/fold.js       # a fold on this machine's GPU, through headless Chrome
```

Model weights are not in the repository: each bundle's location is its `remote:` in `shared/bundles/manifests/index.js`.

## Credits and licence

The code is [Beerware](LICENSE). It grew inside LocalFold, which began as a fork of Martin Steinegger's
[AlphaFold2 WebGPU](https://github.com/martin-steinegger/alphafold2-webgpu); its history and authors are LocalFold's.
The models are their authors': cite the publication of each model you use.
