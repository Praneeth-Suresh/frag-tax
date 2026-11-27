# Running on Slurm

Nothing in the templates is specific to one cluster. Site details are fields of the `slurm:` block
of each config (account, partition, QoS, GPU type, modules, virtualenv, extra `#SBATCH` lines).
User-controlled strings are validated against a strict pattern (no shell metacharacters) and paths
are passed through `shlex.quote`.

## Set up the environment on the cluster

```bash
git clone https://github.com/Praneeth-Suresh/frag-tax && cd frag-tax
uv sync --extra gpu --extra solver          # on a node with network access
export HF_HOME=/scratch/$USER/hf            # model cache, set it in slurm.setup_commands too
```

Put the site-specific parts in your own config copy, for example:

```yaml
slurm: {account: myproj, partition: gpu, gpu_type: a100, time: "02:00:00",
        modules: [cuda/12.4], venv: /home/me/frag-tax/.venv}
```

## Submit

```bash
ftax submit hf_train --config configs/hf_train.yaml --dry-run      # print the script only
ftax submit hf_train --config configs/hf_train.yaml                # write config + script, sbatch
ftax submit fsdp --config configs/fsdp.yaml --set slurm.nodes=2 --set slurm.gpus_per_node=8
```

The launch style follows the config: one GPU is `srun python -m frag_tax.workloads.run`; several GPUs
on a node is `torchrun --standalone`; several nodes is `srun torchrun` with a c10d rendezvous at
the first node. `ftax submit` also creates `slurm.log_dir`, because Slurm does not create the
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
