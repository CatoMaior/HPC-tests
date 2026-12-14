# HPC-Tests

CPU (C, Python) vs. GPU (CUDA) benchmarks for **2D Ising Monte Carlo** simulations and vector addition, created for the Pervasive Computing module at Consorzio IANUA (a.y. 2020/2021) by [CatoMaior](https://github.com/CatoMaior) and [mattelitta](https://github.com/mattelitta).

## Contents

- `isingVanilla.c` / `isingCuda.cu` / `ising.py` — 2D Ising model implementations in C, CUDA, and Python
- `sumVectorsVanilla.c` / `sumVectorsCuda.cu` — Vector addition baseline benchmarks in C and CUDA
- [`Relazione/relazione.pdf`](Relazione/relazione.pdf) ([`relazione.tex`](Relazione/relazione.tex)) — Project report comparing CPU and GPU performance

## Build & Run

Requires `gcc`, NVIDIA CUDA Toolkit (`nvcc`), and `pdflatex` (for the report):

```bash
make
./isingVanilla
./isingCuda
```

Clean compiled binaries:

```bash
make clean
```
