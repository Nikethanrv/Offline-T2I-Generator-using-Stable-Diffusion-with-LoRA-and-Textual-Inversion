import argparse
import torch
from diffusers import StableDiffusionPipeline
import time

def main():
    parser = argparse.ArgumentParser(description="Generate an image from a "
                                                 "text prompt using Stable "
                                                 "Diffusion 1.5.")
    parser.add_argument("prompt", type=str, help="The text prompt "
                                                 "to generate an image from.")
    args = parser.parse_args()

    model_id = "runwayml/stable-diffusion-v1-5"
    device = "cuda"

    print("--- Starting Baseline Inference ---")
    print(f"Model: {model_id}")
    print(f"Prompt: {args.prompt}")

    torch.cuda.reset_peak_memory_stats(device)

    start_time = time.time()

    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32, safety_checker=None)
    pipe = pipe.to(device)

    with torch.no_grad():
        image = pipe(args.prompt).images[0]

    end_time = time.time()

    peak_vram_bytes = torch.cuda.max_memory_allocated(device)
    peak_vram_mb = peak_vram_bytes / (1024 * 1024)
    inference_time = end_time - start_time

    print("\n--- Performance Report ---")
    print(f"Inference Time: {inference_time:.2f} seconds")
    print(f"Peak VRAM Usage: {peak_vram_mb:.2f} MB")

    safe_filename = "".join(c for c in args.prompt if c.isalnum() or c in " ._").rstrip()[:50] + ".png"
    image.save(safe_filename)
    print(f"Image saved as '{safe_filename}'")
    print("-------------------------------")

if __name__ == "__main__":
    main()

'''
--- Performance Report ---
Inference Time: 828.40 seconds
Peak VRAM Usage: 4870.45 MB
Image saved as 'a robotic dog.png'
-------------------------------
'''