import argparse
import torch
from diffusers import StableDiffusionPipeline, DiffusionPipeline
import time
from PIL import Image
import os


def report_vram(label):
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(f"VRAM check at '{label}': {peak_vram_mb:.2f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Generate an image with Stable Diffusion and LoRA support using modern diffusers API.")
    parser.add_argument("prompt", type=str, help="The text prompt to generate an image from.")
    parser.add_argument("--lora_path", type=str, help="Path to the LoRA .safetensors file.")
    parser.add_argument("--lora_scale", type=float, default=1.0, help="LoRA scale/strength (default: 1.0)")
    parser.add_argument("--steps", type=int, default=50, help="Number of inference steps (default: 50)")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="Guidance scale (default: 7.5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    if args.lora_path and not os.path.exists(args.lora_path):
        print(f"Error: LoRA file not found at {args.lora_path}")
        return

    model_id = "runwayml/stable-diffusion-v1-5"
    device = "cuda"
    dtype = torch.float32

    print("--- Starting Modern Stable Diffusion Pipeline with LoRA ---")
    if args.lora_path:
        print(f"LoRA file: {args.lora_path}")
        print(f"LoRA scale: {args.lora_scale}")

    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.time()

    # Load the pipeline
    print("Loading Stable Diffusion Pipeline...")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False
    )
    pipe = pipe.to(device)

    # Enable memory efficient attention if available
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("XFormers memory efficient attention enabled")
    except:
        print("XFormers not available, using standard attention")

    report_vram("Pipeline Loaded")

    # Load LoRA if specified
    lora_loaded = False
    if args.lora_path:
        try:
            print(f"Loading LoRA from {args.lora_path}...")

            # Load LoRA using the modern API
            pipe.load_lora_weights(args.lora_path)

            # Set LoRA scale
            pipe.fuse_lora(lora_scale=args.lora_scale)

            print(f"LoRA loaded successfully with scale {args.lora_scale}")
            lora_loaded = True

        except Exception as e:
            print(f"LoRA loading failed: {e}")

            # Try alternative method
            try:
                print("Trying alternative LoRA loading method...")
                # Load LoRA as adapter
                pipe.load_lora_weights(".", weight_name=os.path.basename(args.lora_path))
                pipe.fuse_lora(lora_scale=args.lora_scale)
                print("LoRA loaded using alternative method")
                lora_loaded = True
            except Exception as e2:
                print(f"Alternative LoRA loading also failed: {e2}")
                print("Proceeding without LoRA...")

    report_vram("LoRA Loaded" if lora_loaded else "LoRA Loading Attempted")

    # Generate image
    print("Generating image...")
    generator = torch.Generator(device).manual_seed(args.seed)

    with torch.no_grad():
        image = pipe(
            prompt=args.prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
            height=512,
            width=512
        ).images[0]

    end_time = time.time()
    inference_time = end_time - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    print("\n--- Final Performance Report ---")
    print(f"Inference Time: {inference_time:.2f} seconds")
    print(f"Peak VRAM Usage: {peak_vram_mb:.2f} MB")
    if args.lora_path:
        print(f"LoRA Status: {'Successfully Applied' if lora_loaded else 'Failed to Load'}")

    # Create filename
    lora_suffix = ""
    if args.lora_path and lora_loaded:
        lora_name = os.path.splitext(os.path.basename(args.lora_path))[0]
        lora_suffix = f"_lora_{lora_name}_scale_{args.lora_scale}"

    safe_filename = "modern_" + "".join(c for c in args.prompt if c.isalnum() or c in " ._").rstrip()[
                                :30] + lora_suffix + ".png"
    image.save(safe_filename)
    print(f"Image saved as '{safe_filename}'")
    print("---------------------------------")


if __name__ == "__main__":
    main()