# knn-mpi — all-k-nearest-neighbors with MPI

Finds the **k = 10 nearest neighbors of every point** in data sets of up to one million
points with 960 dimensions (7.7 GB), split over many processes of an HPC cluster with **MPI**.
The distances are computed with **BLAS** (one matrix product per pair of blocks), and the
communication is hidden behind the computation.

*Homework 2 of Parallel & Distributed Computer Systems (ECE, AUTh, 2026). The original
problem statement is in [`ASSIGNMENT.md`](ASSIGNMENT.md). 🚧 The work is in progress: the code for all
three parts is done, and the measurements on the Aristotle cluster are still running.*

## The three algorithms

All three move blocks of points **around a ring** of `p` processes. At step `s`, process `r`
holds block `(r+s) mod p`. It sends that block on to `r−1` and receives the next block from `r+1`.
Every send and receive is posted *before* the computation of the step and waited *after* it,
so the data travel while the process computes.

| part | idea | distances computed | memory per process |
|---|---|---|---|
| **1. Hide the communication** | brute force: my points against every block that passes by | every one twice | own block + 2 buffers |
| **2. Use the symmetry** | compute each distance once and update the lists of both sides; at the end, an `MPI_Allreduce` with a custom `MPI_Op` that merges k-best lists | every one once | k-best lists for **all n** points |
| **3. Lists travel with the data** | each block carries its own k-best lists around the ring, and the lists return home at the end | every one once | own block + blocks in transit |

**Other details**

- Squared distances come from `‖x‖² + ‖y‖² − 2·XᵀY`, with the product computed by OpenBLAS (`cblas_dgemm`) in tiles. Small negative values are clamped to 0, and the square root is taken only for the output.
- The MPI asynchronous progress thread (`MPIR_CVAR_ASYNC_PROGRESS=1`, `MPI_THREAD_MULTIPLE`) moves large messages while the process is inside BLAS.
- Part 1 has `-m sync | compute | comm` modes. They measure how much communication is actually hidden.
- Each process reads only its own share of the `.mat` file (MATIO partial reads).

## Build and run

Requirements: an MPI implementation, OpenBLAS, MATIO and HDF5.

```bash
cd src
make                 # builds ./knn
make test            # every part on 1..5 processes (odd and even p), checked against a direct search

# on a laptop
mpirun -np 4 ./knn personal 3 -a <seed> -n 20000 -v 100

# on a Slurm cluster (job scripts in src/jobs/)
sbatch --ntasks=32 jobs/scaling.sh
```

`./knn DATA PART [options]` takes `DATA` = `mnist | sift1m | gist1m | personal | file.mat` and `PART` = `1 | 2 | 3`.
The options are `-o out.mat` (write the indices and distances) and `-v S` (check S sample points against a direct search).

## Repository layout

| path | content |
|---|---|
| `src/main.c` | driver: reading, timing, checking, CSV output |
| `src/parts.c` | the three ring algorithms |
| `src/kernel.c` | BLAS distance tiles and the k-best list operations |
| `src/jobs/` | Slurm batch scripts for every experiment |
| `starter/` | the I/O code that came with the assignment |
| `slurm.md` | notes on the Slurm and MPI terms |
| `ai/` | logs of the AI-assistant sessions, which the course requires |
