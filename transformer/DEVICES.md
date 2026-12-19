# Optional Torch inference

Puffin uses NumPy on the CPU by default. PyTorch is optional. To use the same [checkpoint](checkpoints/span/) in an environment with NumPy and PyTorch, run this from the repository root.

~~~python
import puffin

model = puffin.load("torch-cpu")
print(model.device, model.weights_sha256)
raw, ids, stop = model.sample(b"A little bird", seed=1001, max_tokens=16)
print(raw, stop)
scores = puffin.compare_context(model, b"A little bird flew through the hills.", 4)
print(scores["reset_minus_intact"])
~~~

| Device | Execution |
| --- | --- |
| `torch-cpu` | PyTorch on the CPU |
| `cuda` | Current visible CUDA device at load time |
| `cuda:0`, `cuda:1`, … | Explicit index among visible CUDA devices |

Use `python puffin.py --device torch-cpu --info` to print the selected device and checkpoint digests. For a different trusted checkpoint directory, call `transformer.devices.load_device(directory, "torch-cpu")`. The public `puffin.load` also checks the pinned digests for the default model.

The loader reports unavailable devices and missing dependencies as errors. It never retries on the CPU. The same [reader](inference.py) checks the manifest, hashes, tokenizer and weights before any parameters move to the selected device. Training code is independent.

Weights, attention and cached keys and values stay on the chosen device. For incremental calls, pass a fresh `cache = []` to `model.forward(ids, cache, last=True)` and supply only new IDs each time. The list holds opaque state for one model and request. The fixed NumPy `KV` object is specific to the reference reader. Logits return as NumPy float32 arrays. Sampling and context scoring use Puffin's existing CPU code. Each GPU call copies its output back to the host.

Inference disables autocast and rejects reduced matrix precision. Use full float32 precision and leave `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` unset. The loader leaves process-wide Torch settings alone. Record the device, library versions, checkpoint digests and seed when replaying a run. Small rounding differences can change the sampling tickets and all subsequent tokens.

## Offline checks

Run `python -O transformer/test_devices.py -v` in the full checkout with one CPU thread. The suite checks both published context sizes, full and incremental logits, future masking, position offsets, per-target context scores and repeated seeded sampling. Its absolute tolerance for logits and token costs is 0.0001. Inspect the skip lines to see which backends actually ran.

**Validation status.** The CPU checks passed with Python 3.14.7, NumPy 2.5.5 and PyTorch 2.16.0+cpu. CUDA execution and performance remain unverified. The CPU-only build rejected CUDA requests and failed the required GPU check as intended.

## Isolated CUDA check

Use a separate virtual environment with NumPy, a CUDA-enabled PyTorch build and a compatible NVIDIA driver. The example assumes the environment is at `../puffin-cuda`. Run in a fresh PowerShell session from the repository root. The `-I` flag keeps an inherited `PYTHONPATH` or user installation from supplying a different Torch build.

~~~powershell
$py = "../puffin-cuda/Scripts/python.exe"
$env:CUDA_VISIBLE_DEVICES = "0"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
& $py -I -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
& $py -I -O transformer/test_devices.py --require-cuda -v
~~~

The required check enables deterministic Torch algorithms for that process. It exercises both `cuda` and the concrete device index, verifies GPU placement, and compares results with the NumPy reader. Require a successful exit and an explicit pass for `test_cuda` before claiming hardware validation. Repeat with the desired physical GPU visible for each target host.
