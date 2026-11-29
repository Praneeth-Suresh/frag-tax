# Running on Slurm

Nothing in the templates is specific to one cluster. Everything site-specific lives in one
**cluster profile**, a YAML file that is never committed. The `slurm:` block of a workload config
may still override a value for a single job.

## The cluster profile

```bash
cp cluster/profile.example.yaml cluster/profile.local.yaml     # git-ignored
$EDITOR cluster/profile.local.yaml
ftax submit hf_train --config configs/hf_train.yaml --dry-run  # reads the profile it finds
```

`ftax` uses `--profile PATH`, else `$FTAX_CLUSTER_PROFILE`, else `cluster/profile.local.yaml`; with
none of them the scripts carry no site details. [`cluster/profile.example.yaml`](https://github.com/Praneeth-Suresh/frag-tax/blob/main/cluster/profile.example.yaml)
documents every field. The groups are:

| group | holds |
|---|---|
| `slurm` | account, partitions (GPU type, GPUs, CPUs, memory, time limit and node count of each), QOS, constraint, `--gres` style, default time per job type, extra `#SBATCH` and `srun` arguments |
| `software` | `modules`, a virtualenv, or an Apptainer / Enroot container with bind mounts, plus setup commands |
| `paths` | project, scratch, trace output and Hugging Face cache directories; whether compute nodes have internet |
| `launch` | `torchrun` or `srun`, how to find the head node, rendezvous port, network interface variables |
| `expected` | the PyTorch, CUDA and driver versions the cluster has, which `ftax check-env` compares with the node |

A field you do not know stays `null`. `ftax preflight` lists what is still unknown and `check-env`
reports the version facts as unknown; nothing is guessed. A bad file stops with the field and the
fix, for example `slurm.partitions.0.max_time: must look like MM, HH:MM:SS`. A request that cannot
fit the partition (too many GPUs per node, a time above its limit) is refused before `sbatch`.

**Worked example.** With the example profile, `ftax submit fsdp --config configs/fsdp.yaml --dry-run
--set slurm.nodes=2` renders (header shortened):

```bash
#SBATCH --gres=gpu:a100:4
#SBATCH --account=example-account
#SBATCH --partition=gpu
module load cuda/12.4
source /scratch/example/frag-tax-venv/bin/activate
export HF_HOME=/scratch/example/hf
export HF_HUB_OFFLINE=1
HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
srun torchrun --nnodes="$SLURM_NNODES" --nproc_per_node=4 --rdzv_backend=c10d ...
```

The values are made up (`example-account`, `/scratch/example`); the golden scripts in
`tests/data/golden/profile_*.sbatch` pin every variant (Apptainer, Enroot, the `srun` launcher,
interface variables, the `--gpus-per-node` style).

## Set up the environment on the cluster

```bash
git clone https://github.com/Praneeth-Suresh/frag-tax && cd frag-tax
uv sync --extra gpu --extra solver          # on a node with network access
```

Put the cache and software settings in the profile (`paths.cache_dir`, `software`), not in each
config. For a new cluster, do not start with a workload: follow
[the first cluster session](first-cluster-session.md) (preflight on the login node, prefetch, a
one-minute environment test, the micro-benchmarks, then one short workload).

## Submit

```bash
ftax submit hf_train --config configs/hf_train.yaml --dry-run      # print the script only
ftax submit hf_train --config configs/hf_train.yaml                # write config + script, sbatch
ftax submit fsdp --config configs/fsdp.yaml --set slurm.nodes=2 --set slurm.gpus_per_node=8
```

The launch style follows the config: one GPU is `srun python -m frag_tax.workloads.run`; several GPUs
on a node is `torchrun --standalone`; several nodes is `srun torchrun` with a c10d rendezvous at
the head node. With `launch.launcher: srun` each GPU is one Slurm task and `RANK`, `LOCAL_RANK` and
`WORLD_SIZE` come from `SLURM_PROCID`, `SLURM_LOCALID` and `SLURM_NTASKS`. `ftax submit` also creates `slurm.log_dir`, because Slurm does not create the
directory of `--output` and the job would otherwise fail silently.

## Sweeps

```yaml
# sweep.yaml
name: alloc-x-batch
grid:
  alloc.conf: ["", "expandable_segments:True", "max_split_size_mb:128", "roundup_power2_divisions:4"]
  batch_size: [2, 4, 8]
```

```bash
ftax submit hf_train --config configs/hf_train.yaml --sweep sweep.yaml --out results/sweep1 --dry-run
ftax submit hf_train --config configs/hf_train.yaml --sweep sweep.yaml --out results/sweep1
```

Every grid point is validated before anything is written. The sweep writes one directory per point
(`config.yaml`, `job.sbatch`, later `trace_rank*.ftrace`) and `results/sweep1/manifest-<name>.json`
listing run id, overrides, paths and Slurm job id.

## Collect results

```bash
ftax report --sweep results/sweep1/manifest-alloc-x-batch.json --out reports/sweep1
```

reads every `trace_rank*.ftrace` named in the manifest, replays all policies and writes
`results.csv`, `results.parquet`, `plots/` and `report.md`. Add `--capacity 80GiB` to predict where
each policy would run out of memory on a given device.

## Troubleshooting

* `RingBufferOverflowError`: raise `capture.max_entries` and re-run (the run is not usable).
* Job fails instantly with no log: the `slurm.log_dir` must exist at submission time.
* `ftax validate` mismatch on a real trace: see
  [validation on the cluster](validation-on-cluster.md).
