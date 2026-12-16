# Bundled code and data

## OpenMX 4.0 and Database (2019)

Numerical routines in C from a version based on openmx4.0_gpu v1.1.1 (`e227507f`), the GPU port of OpenMX 4.0, were ported to Python for CatHamIP and modified to compute H₀ and S in batches.

The OpenMX copyright notice reads “Copyright (c) Taisuke Ozaki and OpenMX contributors”. Hiroyuki Kawai wrote the GPU port in openmx4.0_gpu. Both OpenMX and the GPU modifications are distributed under GPL-3.0-or-later. [Upstream authorship and license notice](https://github.com/dc1394/openmx4.0_gpu/blob/e227507f4c06185f7086b6fb6dbc7ebd3bd20f4b/README.md) · [Upstream LICENSE](https://github.com/dc1394/openmx4.0_gpu/blob/e227507f4c06185f7086b6fb6dbc7ebd3bd20f4b/LICENSE) · [Bundled LICENSE](LICENSE)

| CatHamIP file | Upstream routines and principal modifications | Created | Last modified |
|---|---|---|---|
| `src/cathamip/openmx/_h0_radial.py` | Batched the interpolation and radial transforms from RadialF, FT_PAO, FT_NLP, NLRF_BesselF (Set_Nonlocal.c), and FT_ProExpn_VNA across grid points in PyTorch. Read partial-core densities and shared the logarithmic density interpolation with Bader analysis | 2026-11-25 | 2026-12-17 |
| `src/cathamip/openmx/_two_center.py` | Batched the two-center integrals from Set_OLP_Kin and Set_ProExpn_VNA by element pair and displacement in PyTorch | 2026-11-25 | 2026-12-07 |
| `src/cathamip/openmx/_openmx_tables.py` | Computed the coefficients and quadrature nodes from Gaunt.c, SetPara_DFT.c, and Gauss_Legendre2 in NumPy | 2026-11-26 | 2026-11-26 (numerical routines), 2026-11-27 (UTF-8 input), 2026-12-07 (comments and messages) |
| `src/cathamip/openmx/assembly.py` | Grouped neighbor selection from truncation.c and projector sums from Set_ProExpn_VNA by element pair in PyTorch | 2026-11-25 | 2026-12-07 |

Riccardo Gusmeroli wrote s3j in the upstream Gaunt.c. Its license is GPL-2.0-or-later. CatHamIP's wigner3j evaluates the finite Racah sum using factorials for integer orbital angular momenta. [Upstream s3j notice](https://github.com/dc1394/openmx4.0_gpu/blob/e227507f4c06185f7086b6fb6dbc7ebd3bd20f4b/source/Gaunt.c#L69)

`src/cathamip/resources/DFT_DATA19.zip` contains 77 PAO files and 77 VPS files from OpenMX Database (2019), one of each for every element included. Of these 154 files, 150 were distributed with that openmx4.0_gpu-based version. The remaining four files, the Pr and Pm PAOs (Pr8.0 and Pm8.0) and their PBE19 VPS files, came from the official Database (2019). The authors hold the copyright to the data, which are distributed under the GNU GPL. The contributors are T. Ozaki and H. Kawai. `src/cathamip/resources/manifest.json` lists the SHA-256 hash of each file. [Database (2019) distribution terms and authors](https://www.openmx-square.org/vps_pao2019/) · [Pr](https://www.openmx-square.org/vps_pao2019/Pr/index.html) · [Pm](https://www.openmx-square.org/vps_pao2019/Pm/index.html)

The `NOTICE.txt` bundled in CatHamIP's `DFT_DATA19.zip` was created on 2026-11-26 and modified on 2026-11-27 to specify that the archive contains the files for the 77 elements in CatHamIP's OpenMX basis table. The PAO and VPS files and COPYING retain their original contents.

## fairchem and torch-dftd

The eSEN layers in `src/cathamip/model/layers.py` and the batched radial network operations in `src/cathamip/model/fast.py` are based on the fairchem implementation. Copyright (c) Meta, Inc. and its affiliates. [fairchem MIT License](https://github.com/facebookresearch/fairchem/blob/main/LICENSE.md)

`src/cathamip/resources/dftd3_params.npz` contains the DFT-D3 parameters from torch-dftd commit `d7fcf63191db2114535d265a2ea6506bc17a2baf`. Copyright (c) 2021 Preferred Networks, Inc. The bundled `src/cathamip/resources/D3-NOTICE.txt` gives the file's SHA-256 hash and original sources. [torch-dftd distribution files](https://github.com/pfnet-research/torch-dftd/tree/d7fcf63191db2114535d265a2ea6506bc17a2baf/torch_dftd/nn/params)

The following MIT License applies to both.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Training data and teacher model for the bundled models

CatHamIP was trained on energies, forces, and stress from MatPES-PBE 2025.2 (Materialyze.AI and the Materials Project). The data card lists BSD-3-Clause. The original paper is “A Foundational Potential Energy Surface Dataset for Materials” by A. D. Kaplan, R. Liu, J. Qi, T. W. Ko, B. Deng, J. Riebesell, G. Ceder, K. A. Persson, and S. P. Ong. [Official data card](https://huggingface.co/datasets/materialyze/matpes) · [Original paper](https://doi.org/10.48550/arXiv.2503.04070) · [Official LICENSE](https://github.com/materialyzeai/matpes/blob/main/LICENSE)

Yang Zhong, “The code and network weights of the universal SOC Hamiltonian model (Uni-HamGNN)”, 2025, DOI 10.5281/zenodo.17239078. CatHamIP was pretrained on ΔH derived from the spin-independent Hamiltonians predicted by Uni-HamGNN 2.1. Both sets of CatHamIP weights are original parameters trained for CatHamIP. The Zenodo distribution record lists CC BY 4.0, and the README accompanying the inference code lists GPL version 3. The CatHamIP distribution excludes the original teacher weights, the teacher inference code, and the MatPES data files. [Zenodo distribution record](https://zenodo.org/records/17239078) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Inference code and README](https://zenodo.org/records/17239078/files/Codes.zip)

### MatPES BSD 3-Clause License

BSD 3-Clause License

Copyright (c) 2022, Materialyze.AI lab
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
