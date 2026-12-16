# Run Module C on Google Colab

Use this backup only if the [lab A100 request](module_c_run_request.md) cannot be fulfilled. Keep the campaign on one platform.

Use a private Colab notebook and a private Google Drive folder. The source archive contains team code. The output contains prompts, answers and machine metadata. Keep both private. No GitHub push is needed.

## 1. Choose the runtime

1. Open [Colab](https://colab.research.google.com/) and upload [module_c_colab.ipynb](../notebooks/module_c_colab.ipynb) from your local notebooks folder.
2. Under **Runtime → Change runtime type**, choose **A100**. Prefer 80 GB if available. A 40 GB A100 is acceptable as a separate Colab comparison. The first cell checks the assigned hardware, free memory and driver before installing packages. [Colab availability and session limits vary](https://research.google.com/colaboratory/faq.html).
3. Use a fresh runtime. The team pins Python 3.12, PyTorch 2.13, vLLM 0.32 and FlashInfer 0.7.0.post1. The notebook uses a separate environment, checks [CUDA 13 driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html), BF16 computation and NVML counters, then downloads the pinned Qwen snapshot and GSM8K split. A failed check means stop before formal work. Use another compatible A100 runtime if necessary. Do not substitute T4, L4, quantized weights, a different attention backend or a smaller model.
4. Budget **6–8 hours**, potentially longer under memory pressure. The original A100 means suggest about 1.5 hours for 600 single-job questions around 9 seconds each, 2.1 hours for 3,600 concurrent questions using the midpoint of 2.74 and 1.55 GPU-s/question, and 1.1 hours for 1,800 routing questions using 2.26 GPU-s/question. These are planning proxies. New outputs, server compilation, downloads, Drive writes and the GPU allocation affect elapsed time. Use the first matched block to refine your estimate.

## 2. Load the correct code

The default **upload** mode uses the local Git snapshot. In PowerShell at the repository root, recreate it if needed from the reviewed commit:

```powershell
git switch lucy-module-c
git rev-parse HEAD
git archive --format=zip --output=.venv/module_c_source.zip HEAD -- mas scripts configs requirements.txt tests/test_c_layouts.py
```

Run cells in order. Select **.venv/module_c_source.zip** when prompted. Verify the printed commit matches your local revision. Keep this SHA for import. The Git archive comment identifies the revision. It is not a digital signature, so use your own original file. No .git folder is included. The runner records the archive revision in env.source_commit.

Alternatively, **github** mode works only after the reviewed commit is pushed to lucy-module-c. If your account permits it, create a short-lived [fine-grained GitHub token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens) restricted to this repository with read-only Contents access. In Colab's key icon, add GH_TOKEN and allow this notebook access. The notebook uses Git askpass for a sparse clone. Never enter a token in a cell, remote URL, archive or chat. If access is unavailable, use upload mode. Revoke access after cloning.

## 3. Run and resume

- Leave MODE as **both** for the fewest server launches. Authorize the Drive mount. Keep the printed campaign folder and commit. GPU work is sequential on device 0. W&B is disabled.
- Each suite first runs all its three-question checks (8 C2 and 2 C3). The runner checks 54 calls per smoke workload, valid grading, finite cache metrics and zero errors. A failed check stops progress. Inspect truncation and sample answers if accuracy or output length looks unusual. Use **smoke-only** for manual review before formal runs. Re-enter **both** in the parameters cell and rerun the experiment cell afterwards.
- C2 compares baseline, shared, shared_revision and shared_revision_concise at concurrency 1 with 50 questions and 32 with 300 questions. C3 compares degree-two ring and random sparse debate at concurrency 32 with 300 questions and an 11 GiB KV cap. Both use six agents, three rounds, DAG dispatch, BF16, FlashInfer, prefix caching and seeds 0–2. The random peer selection is deterministic per question, round and agent. Each arm gets two warm-up jobs and a prefix-cache reset.
- Keep all 30 formal runs. Reusing older lab controls or cutting seeds would break matching or the three-seed analysis. The runner rotates arm order by seed, keeps one server per suite and saves only completed, validated records under **MyDrive/HPML-Team21/CAMPAIGN/COMMIT/runs**. Smoke records and incomplete staging folders are excluded from the export.
- If interrupted, reconnect and rerun in order with the same source and campaign. Never run two sessions on one campaign. Completed records are checked before skipping. To split sessions, select **final_c2_layouts** or **final_c3_routing**. Keep the same GPU model, memory, driver, power limit and software versions. A replacement GPU with matching specifications is allowed between complete blocks. Within each suite, seed and concurrency block all arms must use one physical GPU. If the UUID changes mid-block, move that incomplete block's directories, including completed arms with the same seed and concurrency, to a separate backup folder outside the campaign and rerun the block. A different hardware or software configuration requires a fresh campaign. Preserve all earlier data separately.
- The lab reference is an A100-SXM4-80GB at 400 W. The saved FlashInfer reference uses driver 620.70.06. Colab can differ in memory, power limit, clocks, host CPU and scheduling. At 40 GB the C2 default 90% utilization leaves less cache capacity. C3 fixes KV bytes only. Report the actual environment from config.json. Compare treatments within this campaign and keep historical lab results separate.
- Run the export cell after both suites finish. It verifies all 30 runs and writes **module_c_results.zip** beside the runs folder. Download that file from Drive and confirm its size matches the printed byte count. Disconnect and delete the runtime.

## 4. Import and analyze on Windows

Run in PowerShell from the same checkout. Use the recorded SHA in place of HEAD if you have since made other commits. The importer rejects unexpected paths, incompatible cohorts, partial results and existing suite folders.

```powershell
$python = ".venv/Scripts/python.exe"
$revision = git rev-parse HEAD
& $python scripts/colab_c.py import "$HOME/Downloads/module_c_results.zip" --commit $revision
if ($LASTEXITCODE -ne 0) { throw "Import failed. Keep the original archive." }
& $python scripts/analyze_c.py
$tables = "results/tables/module_c"
$original = Import-Csv "$tables/comparisons.csv"
$followup = Import-Csv configs/module_c_followup.csv
($original + $followup) | Export-Csv "$tables/combined.csv" -NoTypeInformation -Encoding utf8
& $python scripts/stats.py "$tables/combined.csv" --margin-pp 3 --out-dir "$tables/followup"
git status --short
```

Use the existing local environment, which includes requirements-analysis.txt and aiohttp. Keep the original nine-condition tables separate. The combined run adjusts 14 layout comparisons together and the routing comparison separately. The 3 pp margin is exploratory unless independently agreed before running. Inspect confidence intervals, completion tokens, truncation, full and steady GPU time, latency, prefix hits, peak KV usage and preemptions. Update the [report and blog](module_c.md) only after reviewing the actual records. The existing cache chart describes lab data only. Do not overwrite it with mixed hardware results.
