# engine.py
import argparse
import torch
from diffusers import StableDiffusionPipeline
import time

def main():
    parser = argparse.ArgumentParser(description="Generate an image with the final, stable, and optimized engine.")
    parser.add_argument("prompt", type=str, help="The text prompt to generate an image from.")
    args = parser.parse_args()

    # Using the model ID from your first stable run, which we know works.
    model_id = "sd-legacy/stable-diffusion-v1-5"
    device = "cuda"

    print("--- Starting Final Engine Inference ---")
    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.time()

    # 1. Load the pipeline in memory-saving float16
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None
    )
    pipe = pipe.to(device)

    # 2. Apply the stable VRAM optimization
    # This reduces VRAM usage significantly without causing the black image bug.
    print("Enabling Attention Slicing for VRAM optimization...")
    pipe.enable_attention_slicing()

    # 3. Generate the image
    print("Generating image...")
    with torch.no_grad():
        image = pipe(args.prompt, num_inference_steps=50).images[0]

    end_time = time.time()
    inference_time = end_time - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    print("\n--- Final Performance Report ---")
    print(f"Inference Time: {inference_time:.2f} seconds")
    print(f"Peak VRAM Usage: {peak_vram_mb:.2f} MB")

    safe_filename = "engine_" + "".join(c for c in args.prompt if c.isalnum() or c in " ._").rstrip()[:50] + ".png"
    image.save(safe_filename)
    print(f"Image saved as '{safe_filename}'")
    print("---------------------------------")

if __name__ == "__main__":
    main()

'''
float16:
--- Final Performance Report ---
Inference Time: 297.79 seconds
Peak VRAM Usage: 2675.41 MB
Image saved as 'engine_a robotic dog.png' -> black image

float32:
--- Final Performance Report ---
Inference Time: 1233.05 seconds
Peak VRAM Usage: 4870.45 MB
Image saved as 'engine_a robotic dog.png' -> proper image
---------------------------------
'''