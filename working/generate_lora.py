# lora_engine_fast.py
import argparse
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler # Import the new scheduler
import time

def main():
    parser = argparse.ArgumentParser(description="Generate a styled image with a fast and stable engine.")
    parser.add_argument("prompt", type=str, help="The text prompt to generate an image from.")
    parser.add_argument("--lora_path", type=str, required=True, help="Path to the LoRA file (.safetensors).")
    args = parser.parse_args()

    model_id = "runwayml/stable-diffusion-v1-5"
    device = "cuda"

    print("--- Starting Fast Engine Inference (float32 + DPM Solver) ---")
    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.time()

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None
    )

    # --- THE SPEED OPTIMIZATION ---
    # Swap the default scheduler for the faster DPM Solver
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    # ------------------------------

    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    pipe.load_lora_weights(args.lora_path)

    print("Generating image with fewer steps...")
    with torch.no_grad():
        # Generate with only 25 steps instead of 50
        image = pipe(args.prompt, num_inference_steps=25).images[0]

    end_time = time.time()
    inference_time = end_time - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    print("\n--- Final Performance Report ---")
    print(f"Inference Time: {inference_time:.2f} seconds")
    print(f"Peak VRAM Usage: {peak_vram_mb:.2f} MB")

    safe_filename = "fast_lora_" + "".join(c for c in args.prompt if c.isalnum() or c in " ._").rstrip()[:50] + ".png"
    image.save(safe_filename)
    print(f"Image saved as '{safe_filename}'")
    print("---------------------------------")

if __name__ == "__main__":
    main()

'''
--- Final Performance Report ---
Inference Time: 948.69 seconds
Peak VRAM Usage: 5463.38 MB
Image saved as 'fast_lora_a dog arcane style.png' -> working
---------------------------------
'''