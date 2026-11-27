# Fragmentation report

Lower bounds are valid for *any* allocator serving the same allocation/free sequence (see `docs/lower-bounds.md`). **Online** policies could run inside a real allocator; **offline** ones see the future and only give a feasible upper bound on OPT.

## Range per trace: LB <= OPT <= best feasible packing

| trace | LB0 (req) | LB0 (512 B) | LB headline | window MIP | best packing | PyTorch peak reserved | overhead |
|---|---|---|---|---|---|---|---|
| synthetic_training.ftrace | 1015.81 MiB | 1015.82 MiB | 1016.00 MiB | 576.56 MiB (optimal) | 1016.00 MiB (sweep) | 1.08 GiB | 94.00 MiB (9.3%) |
| synthetic_fsdp.ftrace | 1.06 GiB | 1.06 GiB | 1.06 GiB | 696.03 MiB (optimal) | 1.06 GiB (first_fit:area_desc) | 1.38 GiB | 328.00 MiB (30.1%) |
| synthetic_inference.ftrace | 1.42 GiB | 1.42 GiB | 1.42 GiB | 1.42 GiB (time_limit) | 1.42 GiB (first_fit:size_desc) | 5.92 GiB | 4.51 GiB (318.2%) |
| synthetic_lora.ftrace | 1.25 GiB | 1.25 GiB | 1.26 GiB | 1.23 GiB (optimal) | 1.26 GiB (first_fit:size_desc) | 1.44 GiB | 186.00 MiB (14.5%) |

## Online policies

| trace | policy | peak reserved | peak allocated | overhead vs LB | OOMs |
|---|---|---|---|---|---|
| synthetic_training.ftrace | pytorch_native | 1.08 GiB | 1.00 GiB | 9.3% | 0 |
| synthetic_training.ftrace | pytorch_native@expandable_segments:True | 1.01 GiB | 1015.82 MiB | 1.6% | 0 |
| synthetic_training.ftrace | pytorch_native@max_split_size_mb:128 | 1.08 GiB | 1.00 GiB | 9.3% | 0 |
| synthetic_training.ftrace | pytorch_native@roundup_power2_divisions:4 | 1.13 GiB | 1.11 GiB | 13.8% | 0 |
| synthetic_training.ftrace | bestfit_global | 1.07 GiB | 1015.82 MiB | 8.1% | 0 |
| synthetic_training.ftrace | size_classes | 1.83 GiB | 1.11 GiB | 84.4% | 0 |
| synthetic_training.ftrace | buddy | 1.33 GiB | 1.31 GiB | 33.7% | 0 |
| synthetic_training.ftrace | learned | 1.11 GiB | 1015.82 MiB | 12.0% | 0 |
| synthetic_fsdp.ftrace | pytorch_native | 1.38 GiB | 1.06 GiB | 30.1% | 0 |
| synthetic_fsdp.ftrace | pytorch_native@expandable_segments:True | 1.29 GiB | 1.06 GiB | 21.1% | 0 |
| synthetic_fsdp.ftrace | pytorch_native@max_split_size_mb:128 | 1.38 GiB | 1.06 GiB | 30.1% | 0 |
| synthetic_fsdp.ftrace | pytorch_native@roundup_power2_divisions:4 | 1.43 GiB | 1.12 GiB | 34.7% | 0 |
| synthetic_fsdp.ftrace | bestfit_global | 1.38 GiB | 1.06 GiB | 30.1% | 0 |
| synthetic_fsdp.ftrace | size_classes | 1.57 GiB | 1.12 GiB | 47.5% | 0 |
| synthetic_fsdp.ftrace | buddy | 1.75 GiB | 1.50 GiB | 64.4% | 0 |
| synthetic_fsdp.ftrace | learned | 1.38 GiB | 1.06 GiB | 30.1% | 0 |
| synthetic_inference.ftrace | pytorch_native | 5.92 GiB | 1.42 GiB | 318.2% | 0 |
| synthetic_inference.ftrace | pytorch_native@expandable_segments:True | 1.66 GiB | 1.42 GiB | 17.5% | 0 |
| synthetic_inference.ftrace | pytorch_native@max_split_size_mb:128 | 6.04 GiB | 1.42 GiB | 326.6% | 0 |
| synthetic_inference.ftrace | pytorch_native@roundup_power2_divisions:4 | 3.48 GiB | 1.58 GiB | 146.1% | 0 |
| synthetic_inference.ftrace | bestfit_global | 5.92 GiB | 1.42 GiB | 317.9% | 0 |
| synthetic_inference.ftrace | size_classes | 4.40 GiB | 1.58 GiB | 210.9% | 0 |
| synthetic_inference.ftrace | buddy | 2.05 GiB | 1.70 GiB | 44.6% | 0 |
| synthetic_inference.ftrace | learned | 5.92 GiB | 1.42 GiB | 317.9% | 0 |
| synthetic_lora.ftrace | pytorch_native | 1.44 GiB | 1.26 GiB | 14.5% | 0 |
| synthetic_lora.ftrace | pytorch_native@expandable_segments:True | 1.27 GiB | 1.25 GiB | 1.1% | 0 |
| synthetic_lora.ftrace | pytorch_native@max_split_size_mb:128 | 1.44 GiB | 1.26 GiB | 14.5% | 0 |
| synthetic_lora.ftrace | pytorch_native@roundup_power2_divisions:4 | 1.41 GiB | 1.34 GiB | 12.6% | 0 |
| synthetic_lora.ftrace | bestfit_global | 1.41 GiB | 1.25 GiB | 12.6% | 0 |
| synthetic_lora.ftrace | size_classes | 1.68 GiB | 1.34 GiB | 33.9% | 0 |
| synthetic_lora.ftrace | buddy | 2.14 GiB | 2.12 GiB | 70.1% | 0 |
| synthetic_lora.ftrace | learned | 1.41 GiB | 1.25 GiB | 12.6% | 0 |

## Offline policies (not runnable allocators)

| trace | policy | peak reserved | peak allocated | overhead vs LB | OOMs |
|---|---|---|---|---|---|
| synthetic_training.ftrace | offline_packer | 1016.00 MiB | 1015.82 MiB | 0.0% | 0 |
| synthetic_fsdp.ftrace | offline_packer | 1.06 GiB | 1.06 GiB | 0.0% | 0 |
| synthetic_inference.ftrace | offline_packer | 1.42 GiB | 1.42 GiB | 0.0% | 0 |
| synthetic_lora.ftrace | offline_packer | 1.26 GiB | 1.25 GiB | 0.0% | 0 |

## Plots

![overhead](plots/overhead_by_workload.png)

### synthetic_training.ftrace
![timeline](plots/timeline_synthetic_training.ftrace.png)
![heatmap](plots/heatmap_synthetic_training.ftrace.png)

### synthetic_fsdp.ftrace
![timeline](plots/timeline_synthetic_fsdp.ftrace.png)
![heatmap](plots/heatmap_synthetic_fsdp.ftrace.png)

### synthetic_inference.ftrace
![timeline](plots/timeline_synthetic_inference.ftrace.png)
![heatmap](plots/heatmap_synthetic_inference.ftrace.png)

### synthetic_lora.ftrace
![timeline](plots/timeline_synthetic_lora.ftrace.png)
![heatmap](plots/heatmap_synthetic_lora.ftrace.png)
