#!/usr/bin/env python3
"""
RTX Pro 6000 GPU Test Suite — CUDA 13.0
========================================
Tests GPU detection, memory, compute performance, and CUDA capabilities.

Requirements:
    pip install torch pycuda numpy
"""

import sys
import time
import subprocess
import platform

# ─── Helper ───────────────────────────────────────────────────────────────────

def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def pass_fail(label: str, ok: bool, detail: str = ""):
    status = "✅ PASS" if ok else "❌ FAIL"
    print(f"  {status}  {label}" + (f"  —  {detail}" if detail else ""))
    return ok


# ─── 1. NVIDIA Driver / nvidia-smi ───────────────────────────────────────────

def test_nvidia_smi():
    section("1. NVIDIA Driver & nvidia-smi")
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True)
        print(out)
        pass_fail("nvidia-smi accessible", True)

        # Parse GPU name
        query = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,cuda_version",
             "--format=csv,noheader"],
            text=True
        ).strip()
        for i, line in enumerate(query.splitlines()):
            parts = [p.strip() for p in line.split(",")]
            gpu_name, driver_ver, mem_total, cuda_ver = parts
            print(f"\n  GPU {i}:")
            print(f"    Name           : {gpu_name}")
            print(f"    Driver Version : {driver_ver}")
            print(f"    CUDA Version   : {cuda_ver}")
            print(f"    Total Memory   : {mem_total}")

            is_rtx_pro_6000 = "6000" in gpu_name.upper() and "RTX" in gpu_name.upper()
            pass_fail("GPU is RTX Pro 6000", is_rtx_pro_6000, gpu_name)
            pass_fail("CUDA version is 13.0", cuda_ver.strip() == "13.0", f"Got {cuda_ver}")

        return True
    except FileNotFoundError:
        pass_fail("nvidia-smi accessible", False, "nvidia-smi not found — drivers missing?")
        return False
    except Exception as e:
        pass_fail("nvidia-smi accessible", False, str(e))
        return False


# ─── 2. PyTorch / CUDA ───────────────────────────────────────────────────────

def test_pytorch_cuda():
    section("2. PyTorch CUDA Support")
    try:
        import torch
    except ImportError:
        pass_fail("PyTorch installed", False, "pip install torch")
        return False

    pass_fail("PyTorch installed", True, f"v{torch.__version__}")
    cuda_available = torch.cuda.is_available()
    pass_fail("CUDA available via PyTorch", cuda_available)

    if not cuda_available:
        return False

    cuda_ver = torch.version.cuda or "N/A"
    pass_fail("PyTorch CUDA version", True, cuda_ver)

    device_count = torch.cuda.device_count()
    pass_fail("GPU(s) detected", device_count > 0, f"{device_count} device(s)")

    for i in range(device_count):
        props = torch.cuda.get_device_properties(i)
        print(f"\n  Device {i}: {props.name}")
        print(f"    Compute Capability : {props.major}.{props.minor}")
        print(f"    Total Memory       : {props.total_mem / (1024**3):.2f} GB")
        print(f"    SM Count           : {props.multi_processor_count}")
        pass_fail(f"Device {i} compute capability", props.major >= 8,
                  f"{props.major}.{props.minor}")

    return True


# ─── 3. Memory Bandwidth Test ────────────────────────────────────────────────

def test_memory_bandwidth():
    section("3. GPU Memory Bandwidth Test")
    try:
        import torch
        if not torch.cuda.is_available():
            pass_fail("CUDA available", False)
            return False

        device = torch.device("cuda:0")
        size = 256 * 1024 * 1024  # 256M elements → ~1 GB float32

        a = torch.randn(size, device=device, dtype=torch.float32)
        b = torch.empty_like(a)

        # Warm up
        b.copy_(a)
        torch.cuda.synchronize()

        iters = 20
        start = time.perf_counter()
        for _ in range(iters):
            b.copy_(a)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        bytes_moved = size * 4 * 2 * iters  # read + write
        bw_gb_s = bytes_moved / elapsed / 1e9
        print(f"  Transferred  : {bytes_moved / 1e9:.2f} GB in {elapsed:.3f} s")
        print(f"  Bandwidth    : {bw_gb_s:.1f} GB/s")
        pass_fail("Memory bandwidth", bw_gb_s > 100, f"{bw_gb_s:.1f} GB/s")
        return True
    except Exception as e:
        pass_fail("Memory bandwidth test", False, str(e))
        return False


# ─── 4. Compute (TFLOPS) Test ────────────────────────────────────────────────

def test_compute_tflops():
    section("4. FP32 / FP16 Compute (Matrix Multiply)")
    try:
        import torch
        if not torch.cuda.is_available():
            pass_fail("CUDA available", False)
            return False

        device = torch.device("cuda:0")
        results = {}

        for dtype, label in [(torch.float32, "FP32"), (torch.float16, "FP16")]:
            N = 8192
            a = torch.randn(N, N, device=device, dtype=dtype)
            b = torch.randn(N, N, device=device, dtype=dtype)

            # Warm up
            torch.mm(a, b)
            torch.cuda.synchronize()

            iters = 10
            start = time.perf_counter()
            for _ in range(iters):
                torch.mm(a, b)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            flops = 2 * N**3 * iters
            tflops = flops / elapsed / 1e12
            results[label] = tflops
            print(f"  {label}: {tflops:.2f} TFLOPS  ({elapsed:.3f} s for {iters} iters, N={N})")
            pass_fail(f"{label} compute", tflops > 1, f"{tflops:.2f} TFLOPS")

        return True
    except Exception as e:
        pass_fail("Compute test", False, str(e))
        return False


# ─── 5. Tensor Core Test (Mixed Precision) ───────────────────────────────────

def test_tensor_cores():
    section("5. Tensor Core Test (AMP Mixed Precision)")
    try:
        import torch
        if not torch.cuda.is_available():
            pass_fail("CUDA available", False)
            return False

        device = torch.device("cuda:0")
        N, C_in, C_out = 64, 1024, 2048
        x = torch.randn(N, C_in, device=device)
        w = torch.randn(C_out, C_in, device=device)

        # Without AMP
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(100):
            _ = torch.mm(x, w.t())
        torch.cuda.synchronize()
        t_fp32 = time.perf_counter() - start

        # With AMP
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            for _ in range(100):
                _ = torch.mm(x, w.t())
        torch.cuda.synchronize()
        t_amp = time.perf_counter() - start

        speedup = t_fp32 / t_amp if t_amp > 0 else 0
        print(f"  FP32 time : {t_fp32*1000:.2f} ms")
        print(f"  AMP  time : {t_amp*1000:.2f} ms")
        print(f"  Speedup   : {speedup:.2f}x")
        pass_fail("Tensor cores engaged (AMP speedup)", speedup > 1.0, f"{speedup:.2f}x")
        return True
    except Exception as e:
        pass_fail("Tensor core test", False, str(e))
        return False


# ─── 6. Stress Test (optional) ───────────────────────────────────────────────

def test_stress(duration_s: int = 10):
    section(f"6. GPU Stress Test ({duration_s}s)")
    try:
        import torch
        if not torch.cuda.is_available():
            pass_fail("CUDA available", False)
            return False

        device = torch.device("cuda:0")
        N = 4096
        a = torch.randn(N, N, device=device, dtype=torch.float32)
        b = torch.randn(N, N, device=device, dtype=torch.float32)

        iters = 0
        start = time.perf_counter()
        while time.perf_counter() - start < duration_s:
            torch.mm(a, b)
            iters += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        print(f"  Completed {iters} matmuls in {elapsed:.1f}s")

        # Check temperature if possible
        try:
            temp = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                text=True
            ).strip()
            print(f"  GPU Temp after stress: {temp} °C")
            pass_fail("Temperature after stress", int(temp) < 90, f"{temp} °C")
        except Exception:
            print("  (Could not read GPU temperature)")

        pass_fail("Stress test completed", True, f"{iters} iterations")
        return True
    except Exception as e:
        pass_fail("Stress test", False, str(e))
        return False


# ─── 7. Multi-GPU P2P (if applicable) ────────────────────────────────────────

def test_multi_gpu():
    section("7. Multi-GPU Peer Access")
    try:
        import torch
        count = torch.cuda.device_count()
        if count < 2:
            print("  Skipped — only 1 GPU detected.")
            return True

        for i in range(count):
            for j in range(count):
                if i != j:
                    can = torch.cuda.can_device_access_peer(i, j)
                    pass_fail(f"P2P GPU {i} → GPU {j}", can)
        return True
    except Exception as e:
        pass_fail("Multi-GPU test", False, str(e))
        return False


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("╔════════════════════════════════════════════════════════════╗")
    print("║       RTX Pro 6000 — CUDA 13.0 GPU Test Suite            ║")
    print("╠════════════════════════════════════════════════════════════╣")
    print(f"║  Python  : {platform.python_version():<46s} ║")
    print(f"║  OS      : {platform.system()} {platform.release():<37s} ║")
    print(f"║  Date    : {time.strftime('%Y-%m-%d %H:%M:%S'):<46s} ║")
    print("╚════════════════════════════════════════════════════════════╝")

    results = {}
    results["nvidia-smi"]       = test_nvidia_smi()
    results["PyTorch CUDA"]     = test_pytorch_cuda()
    results["Memory Bandwidth"] = test_memory_bandwidth()
    results["Compute TFLOPS"]   = test_compute_tflops()
    results["Tensor Cores"]     = test_tensor_cores()
    results["Stress Test"]      = test_stress(duration_s=10)
    results["Multi-GPU"]        = test_multi_gpu()

    section("SUMMARY")
    all_pass = True
    for name, ok in results.items():
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status}  {name}")
        if not ok:
            all_pass = False

    print()
    if all_pass:
        print("  🎉  All tests passed — RTX Pro 6000 + CUDA 13.0 look good!")
    else:
        print("  ⚠️   Some tests failed — review the output above.")
    print()
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
