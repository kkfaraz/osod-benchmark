import time
import psutil
import torch
from typing import Dict, Any, Callable
from utils.logger import logger

class HardwareProfiler:
    """
    Profiles hardware utilization (CPU, RAM, GPU, VRAM, Latency).
    """
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.process = psutil.Process()
        
    def profile_inference(self, model_func: Callable, *args, **kwargs) -> Dict[str, Any]:
        """
        Runs a function and measures its resource consumption.
        """
        metrics = {}
        
        # Warmup
        if "cuda" in self.device:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            
        start_time = time.time()
        
        # Initial memory state
        cpu_mem_start = self.process.memory_info().rss
        
        # Execute
        result = model_func(*args, **kwargs)
        
        # Final memory state
        cpu_mem_end = self.process.memory_info().rss
        
        if "cuda" in self.device:
            torch.cuda.synchronize()
            gpu_mem_peak = torch.cuda.max_memory_allocated() / (1024 ** 2) # MB
            metrics["GPU_Memory_Peak_MB"] = float(gpu_mem_peak)
            
        end_time = time.time()
        
        latency = end_time - start_time
        metrics["Latency_Seconds"] = float(latency)
        metrics["FPS"] = float(1.0 / latency) if latency > 0 else 0.0
        metrics["CPU_Memory_Delta_MB"] = float(cpu_mem_end - cpu_mem_start) / (1024 ** 2)
        
        return result, metrics

def calculate_gflops(model, input_size=(1, 3, 800, 800)):
    """
    Estimates GFLOPs of a PyTorch model.
    Note: Requires fvcore or thop. For standalone script, we return an approximation or 
    attempt to import thop.
    """
    try:
        from thop import profile
        device = next(model.parameters()).device
        dummy_input = torch.randn(input_size).to(device)
        macs, params = profile(model, inputs=(dummy_input, ), verbose=False)
        return {"GFLOPs": macs / 1e9, "Parameters_M": params / 1e6}
    except ImportError:
        logger.warning("Please install 'thop' (pip install thop) to calculate GFLOPs.")
        return {"GFLOPs": 0.0, "Parameters_M": sum(p.numel() for p in model.parameters()) / 1e6}
