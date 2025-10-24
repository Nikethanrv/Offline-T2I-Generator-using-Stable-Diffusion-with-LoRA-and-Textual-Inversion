# generate_working.py
import argparse
import torch
from diffusers import UNet2DConditionModel, AutoencoderKL, PNDMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
import time
from PIL import Image

def report_vram(label):
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(f"VRAM check at '{label}': {peak_vram_mb:.2f} MB")

def main():
    parser = argparse.ArgumentParser(description="Generate an image with a stable manual pipeline.")
    parser.add_argument("prompt", type=str, help="The text prompt to generate an image from.")
    args = parser.parse_args()

    model_id = "runwayml/stable-diffusion-v1-5"
    device = "cuda"
    # Everything will be in float32 for maximum stability
    dtype = torch.float32

    print("--- Starting Stable Float32 Inference ---")
    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.time()

    # --- STEP 1: TEXT ENCODING ---
    print("Step 1: Loading Text Encoder...")
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=dtype).to(device)
    report_vram("Text Encoder Loaded")

    text_input = tokenizer([args.prompt], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
    uncond_input = tokenizer([""], padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
    with torch.no_grad():
        prompt_embeds = text_encoder(text_input.input_ids.to(device))[0]
        uncond_embeds = text_encoder(uncond_input.input_ids.to(device))[0]
    text_embeddings = torch.cat([uncond_embeds, prompt_embeds])

    del text_encoder
    torch.cuda.empty_cache()
    print("Step 1: Complete.")

    # --- STEP 2: IMAGE DENOISING (UNET) ---
    print("\nStep 2: Loading UNet...")
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype).to(device)
    scheduler = PNDMScheduler.from_pretrained(model_id, subfolder="scheduler")
    report_vram("UNet Loaded")

    num_inference_steps = 50
    guidance_scale = 7.5
    generator = torch.Generator(device).manual_seed(42)
    latents = torch.randn((1, unet.config.in_channels, 512 // 8, 512 // 8), generator=generator, device=device, dtype=dtype)

    scheduler.set_timesteps(num_inference_steps, device=device)
    # The bug is fixed here. scheduler.init_noise_sigma is just a number.
    latents = latents * scheduler.init_noise_sigma

    print("Performing denoising loop...")
    for t in scheduler.timesteps:
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, t)
        with torch.no_grad():
            noise_pred = unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    del unet
    torch.cuda.empty_cache()
    print("Step 2: Complete.")

    # --- STEP 3: IMAGE DECODING (VAE) ---
    print("\nStep 3: Loading VAE...")
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype).to(device)
    report_vram("VAE Loaded")

    latents = 1 / vae.config.scaling_factor * latents
    with torch.no_grad():
        image = vae.decode(latents).sample

    del vae
    torch.cuda.empty_cache()
    print("Step 3: Complete.")

    # --- 4. Post-processing and Performance Report ---
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.cpu().permute(0, 2, 3, 1).numpy()
    image = (image[0] * 255).round().astype("uint8")
    pil_image = Image.fromarray(image)

    end_time = time.time()
    inference_time = end_time - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024*1024)

    print("\n--- Final Performance Report ---")
    print(f"Inference Time: {inference_time:.2f} seconds")
    print(f"Peak VRAM Usage: {peak_vram_mb:.2f} MB")

    safe_filename = "working_" + "".join(c for c in args.prompt if c.isalnum() or c in " ._").rstrip()[:50] + ".png"
    pil_image.save(safe_filename)
    print(f"Image saved as '{safe_filename}'")
    print("---------------------------------")

if __name__ == "__main__":
    main()

'''
--- Starting Stable Float32 Inference ---
Step 1: Loading Text Encoder...
`torch_dtype` is deprecated! Use `dtype` instead!
VRAM check at 'Text Encoder Loaded': 469.44 MB
Step 1: Complete.

Step 2: Loading UNet...
VRAM check at 'UNet Loaded': 3306.18 MB
Performing denoising loop...
Step 2: Complete.

Step 3: Loading VAE...
VRAM check at 'VAE Loaded': 3683.71 MB
Step 3: Complete.

--- Final Performance Report ---
Inference Time: 92.76 seconds
Peak VRAM Usage: 3683.71 MB
Image saved as 'working_a robotic dog.png'
---------------------------------
'''