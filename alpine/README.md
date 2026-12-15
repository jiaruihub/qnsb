# Running the long experiments on Alpine (CU Boulder Research Computing)

Two experiments are too heavy for a laptop:

| Job | What it computes | Cost on one Apple M4 Pro core | Wall time on one 64-core node |
|---|---|---|---|
| `x2_horizon.sbatch` | X2H: every method tuned on the switching-leader family at T = 10⁶ … 10⁹ | ≈ 27 core-hours | 1 h 44 min (measured) |
| `x4_gate_noise.sbatch` | X4: gate-level amplitude estimation under drift and depolarizing noise | ≈ 15 core-hours | 42.5 min (measured) |

The costs come from timing single full-size runs:
- At T = 10⁹, SW-UCB and D-UCB take 23 s per run and Rexp3 takes 47 s.
- A noisy 9-qubit vote (M = 256) takes 8 s.

Alpine's cores are slower. On 2026-12-07 they took about 2.2 times as long as the M4 Pro's on the X2H smoke runs, and 3 times as long on X4, which used 44.4 core-hours. X2H's full run used 82.2 core-hours, also 3 times its estimate. The jobs' time limits (8 h and 4 h) leave a wide margin.

Expect to wait for a 64-core node. X4 waited 3 h 15 min in the queue, but X2H waited 31.7 h (2026-12-07 to 12-09). After 29.5 h its time limit was lowered from 8 h to 4 h, and it started 2.3 h later. A shorter limit lets the scheduler start the job in more of the gaps between other jobs, and 4 h is enough for either job. To lower a waiting job's limit:

```bash
scontrol update JobId=<jobid> TimeLimit=04:00:00
```

The job keeps its priority and its place in the queue. A limit can be lowered but not raised again.

Both jobs write results as they go and skip finished work when resubmitted, so a job that hits its time limit resumes where it stopped. The analysis (tables and figures) runs on your laptop afterwards, from the copied CSV files.

The partition, QoS and account below follow the CURC documentation:
- partition `acpu`;
- QoS `cpu-normal` (up to 1 day) for the experiments, and `cpu-testing` (up to 1 h and 16 cores) for the smoke check;
- account `ucb-general`. If you have a project allocation, replace it in the `#SBATCH --account` lines.

The whole sequence below was rehearsed on a laptop, with stand-ins for `module` and `conda`, from a copy made by the `rsync` command in step 1. That rehearsal covered setup, the smoke check, resubmission, and runs killed mid-way. On 2026-12-07 the sequence ran on Alpine itself. Setup took 4.5 minutes and the smoke check 1 minute 9 seconds. The one Alpine-specific fix it needed is the login-shell line explained under Notes.

## 0. Logging in

- **Login node.** `ssh IDENTIKEY@login.rc.colorado.edu`, with your IdentiKey and its password. Then approve the Duo push on your phone. If no push arrives, type `yourpassword,phone` (a call) or `yourpassword,sms` (texted codes) at the password prompt (CURC FAQ).
- **Data transfer node.** Copies go through `dtn.rc.colorado.edu`, as CURC asks, not through a login node. It asks for the same password and Duo approval.
- **Host keys.** The first connection to each host asks you to confirm its key. Compare the fingerprint with the list in CURC's documentation: the "Logging in" page for the login node, the "Data transfer" page for the DTN.
- **Every new connection** (ssh, rsync or scp) asks for the password and a Duo approval again.

## 1. Copy the code from the root of your local checkout

```bash
rsync -av --exclude /.venv/ --exclude /results/ --exclude /figures/ --exclude __pycache__ \
    --exclude /.git/ --exclude /manuscript/ ./ \
    IDENTIKEY@dtn.rc.colorado.edu:/projects/IDENTIKEY/q_nonstationary_bandits/
```

- Replace `IDENTIKEY` with your CU login.
- The leading slashes matter: they skip only the top-level `results/` and `figures/`. That way `legacy/experiments/results/`, which the Figure 2 test reads, is still copied.
- The scripts assume the checkout is at `/projects/$USER/q_nonstationary_bandits`. If you put it elsewhere, export `QNSB_ROOT` before `sbatch`.

## 2. Set up the environment once

```bash
ssh IDENTIKEY@login.rc.colorado.edu
module load slurm/alpine
acompile
bash /projects/$USER/q_nonstationary_bandits/alpine/setup_env.sh
exit
```

The script does three things:
- **Environment.** It creates the conda environment at `/projects/$USER/software/anaconda/envs/qnsb`, with Python 3.12, NumPy, Numba, SciPy and Matplotlib.
- **Package cache.** Conda's package cache goes to `/projects/$USER/.conda_pkgs`. CURC recommends keeping both under `/projects`, because the home directory is small. `~/.condarc` is not changed.
- **Tests.** It runs the circuit and amplitude-estimation tests. The reference data in `tests/reference/` travel with the checkout.

It ends with `environment ready`.

Instead of the interactive `acompile` session, you can submit the same script as a batch job on the compile partition. On 2026-12-07 this took 4.5 minutes:

```bash
module load slurm/alpine
sbatch --partition=acompile --qos=compile --account=ucb-general --ntasks=1 --cpus-per-task=4 \
    --mem-per-cpu=3480M --time=01:00:00 --job-name=qnsb-setup \
    --output=/projects/$USER/q_nonstationary_bandits/qnsb-setup-%j.out \
    --wrap="bash -l /projects/$USER/q_nonstationary_bandits/alpine/setup_env.sh"
```

Its log, `qnsb-setup-<jobid>.out`, ends with `environment ready`.

## 3. Check both experiments on the testing QoS (a few minutes)

```bash
cd /projects/$USER/q_nonstationary_bandits
module load slurm/alpine        # login nodes serve several clusters; this selects Alpine's scheduler
sbatch alpine/smoke.sbatch
```

The check passed when `qnsb-smoke-<jobid>.out` ends with `smoke done`.

- **The NOTE line.** A line `NOTE: Figure 2 did not reproduce bit for bit on this platform` is harmless. Figure 2's exact reproduction was verified on macOS, last-digit differences on other hardware are possible, and X2H and X4 don't use it. On Alpine the line does appear: one total differs in its 15th significant digit.
- **Numba cache.** The smoke run also fills Numba's compiled-code cache, which the two long jobs reuse.

## 4. Submit the two experiments

In a new login session, run `module load slurm/alpine` first.

```bash
sbatch alpine/x4_gate_noise.sbatch
sbatch alpine/x2_horizon.sbatch
squeue -u $USER                      # queue state
tail -f qnsb-x2h-<jobid>.out         # progress, one line per finished job
```

If a job stops before printing `done`, submit the same script again. That covers a time limit, a node failure or `scancel`. On a rerun:
- finished jobs are skipped;
- a half-written last line is removed;
- rows written twice are counted once.

Avoid running two copies of the same script at once. The results stay correct, but the allocation is wasted.

Results go to `/scratch/alpine/$USER/qnsb_results/{x2h,x4}`, because CURC asks compute jobs to write to scratch. Scratch files are deleted 90 days after they are created, so copy the results back soon.

## 5. Copy the results back and analyse them (on your laptop)

```bash
# Run from the root of your local checkout.
rsync -av IDENTIKEY@dtn.rc.colorado.edu:/scratch/alpine/IDENTIKEY/qnsb_results/x2h results/
rsync -av IDENTIKEY@dtn.rc.colorado.edu:/scratch/alpine/IDENTIKEY/qnsb_results/x4 results/
mkdir -p results/alpine_logs
scp 'IDENTIKEY@dtn.rc.colorado.edu:/projects/IDENTIKEY/q_nonstationary_bandits/qnsb-*.out' results/alpine_logs/
source .venv/bin/activate
python experiments/x2h_analyze.py
python experiments/x4_gate_noise.py --analyze
```

The analysis writes:
- `results/x2h/x2h_summary.md`;
- `results/x4/x4_summary.md`;
- `figures/x2h_horizon_main.pdf`, a two-panel view used in an earlier draft;
- `figures/x2h_horizon.pdf`, the appendix version: three panels;
- `figures/x4_gate_noise.pdf`.

The `.out` logs record each job's node, software versions and timing, for the paper's software line.

## Notes

- **Login shell.** The job scripts start with `#!/bin/bash -l`. A job submitted from a login node inherits that node's module path, which lacks Alpine's software tree (`/curc/sw/alpine-modules/...`). Without a login shell, `module load miniforge` then fails with "The following module(s) are unknown". This was checked with test jobs on 2026-12-07. One side effect is that each log starts with CURC's welcome text.
- **Processes.** Every job uses one node, with one Python process per core. The scripts keep NumPy and Numba single-threaded so the processes don't oversubscribe the cores.
- **Cores.** `--cpus-per-task=64` restricts the job to nodes with at least 64 cores; `acpu` has nodes with 32, 48, 64 and 128. On a 128-core node you can raise it to 128. The worker count follows `SLURM_CPUS_PER_TASK`.
- **Memory.** Peak memory is at most about 2 GB per worker, below the 3.8 GB per core that Alpine allocates. X2H's measured peak, summed over its 64 workers, was 46 GiB.
  - The largest case is the restart surrogate at T = 10⁹ with its shortest window, at V_T = 250: about a million blocks, measured at 2.1 GB.
  - SW-UCB at its longest window peaks at 0.43 GB.
  - X4's 9-qubit density matrices need under 0.1 GB.
