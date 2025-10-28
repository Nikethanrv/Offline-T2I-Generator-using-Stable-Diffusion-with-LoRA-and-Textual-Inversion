# evaluate.py (with baseline performance tracking)
import os
import torch
from PIL import Image
from tqdm import tqdm
import time  # Make sure time is imported

# --- Your Project's Engine ---
from stable_diffusion_engine3 import StableDiffusionEngine

# --- Baseline Model Logic ---
from diffusers import StableDiffusionPipeline

# --- Metric Libraries ---
from torchmetrics.multimodal import CLIPScore
from torchmetrics.image import StructuralSimilarityIndexMeasure


# --- MODIFIED FUNCTION ---
def run_baseline(prompt, seed, device="cuda"):
    """Generates an image using the standard baseline pipeline and reports performance."""
    model_id = "sd-legacy/stable-diffusion-v1-5"

    # Reset stats and start timer
    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.time()

    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32, safety_checker=None)
    pipe = pipe.to(device)

    generator = torch.Generator(device).manual_seed(seed)
    with torch.no_grad():
        image = pipe(prompt, generator=generator, num_inference_steps=50).images[0]

    # Stop timer and get metrics
    end_time = time.time()
    inference_time = end_time - start_time
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    print(f"  - Baseline Gen Time: {inference_time:.2f}s, Peak VRAM: {peak_vram_mb:.2f} MB")

    del pipe, generator
    torch.cuda.empty_cache()

    return image, inference_time, peak_vram_mb


# --- (calculate_average_clip_score and test_reproducibility are unchanged) ---
def calculate_average_clip_score(image_folder, prompts, device="cuda"):
    """Calculates the average CLIP score for a set of images and prompts."""
    print(f"\nCalculating CLIP score for images in '{image_folder}'...")
    clip_score_fn = CLIPScore(model_name_or_path="openai/clip-vit-base-patch16").to(device)
    total_score = 0
    num_images = 0

    for i, prompt in enumerate(prompts):
        filename = f"image_{i}.png"
        image_path = os.path.join(image_folder, filename)
        if os.path.exists(image_path):
            image = Image.open(image_path).convert("RGB")
            image_tensor = torch.tensor(list(image.getdata()), dtype=torch.uint8).reshape(image.height, image.width, 3)
            image_tensor = image_tensor.permute(2, 0, 1)
            score = clip_score_fn(image_tensor.unsqueeze(0), [prompt])
            total_score += score.detach().item()
            num_images += 1

    return total_score / num_images if num_images > 0 else 0


def test_reproducibility(engine, prompt, seed=42):
    """Tests if the engine produces the same image for the same seed."""
    print("\nTesting reproducibility...")
    image1, _ = engine.generate_image(prompt=prompt, seed=seed)
    image2, _ = engine.generate_image(prompt=prompt, seed=seed)
    img1_tensor = torch.tensor(list(image1.getdata()), dtype=torch.float32).reshape(1, image1.height, image1.width,
                                                                                    3).permute(0, 3, 1, 2) / 255.0
    img2_tensor = torch.tensor(list(image2.getdata()), dtype=torch.float32).reshape(1, image2.height, image2.width,
                                                                                    3).permute(0, 3, 1, 2) / 255.0
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
    score = ssim(img1_tensor, img2_tensor)
    return score.item()


def main():
    # --- SETUP ---
    test_prompts = [
        "a photorealistic portrait of an ancient warrior queen",
        "a synthwave painting of a retro-futuristic city with flying cars",
        "concept art of a mysterious, glowing mushroom forest at night, cinematic lighting",
        "a high-quality photograph of a delicious hamburger on a wooden table",
        "an abstract painting representing the feeling of joy, vibrant colors"
    ]
    seed = 42
    num_steps = 50

    output_dir_mine = "../results/control_experiment_1/custom_engine"
    output_dir_baseline = "../results/control_experiment_1/baseline"
    os.makedirs(output_dir_mine, exist_ok=True)
    os.makedirs(output_dir_baseline, exist_ok=True)

    my_engine = StableDiffusionEngine()
    my_engine.clear_enhancements()

    # --- IMAGE GENERATION (Custom Engine) ---
    print("--- Generating images with YOUR engine ---")
    my_engine_times = []
    my_engine_vrams = []
    for i, prompt in enumerate(tqdm(test_prompts, desc="My Engine")):
        image, metadata = my_engine.generate_image(prompt=prompt, seed=seed, num_inference_steps=num_steps)
        if image:
            my_engine_times.append(metadata.get('inference_time', 0))
            my_engine_vrams.append(metadata.get('peak_vram_mb', 0))
            image.save(os.path.join(output_dir_mine, f"image_{i}.png"))

    # --- IMAGE GENERATION (Baseline) ---
    print("\n--- Generating images with BASELINE engine ---")
    baseline_times = []
    baseline_vrams = []
    baseline_failed = False
    for i, prompt in enumerate(tqdm(test_prompts, desc="Baseline Engine")):
        try:
            image, inf_time, vram_mb = run_baseline(prompt, seed=seed)
            if image:
                baseline_times.append(inf_time)
                baseline_vrams.append(vram_mb)
                image.save(os.path.join(output_dir_baseline, f"image_{i}.png"))
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print(f"\n--- OOM ERROR DETECTED ---")
                print(f"Baseline failed on prompt {i+1} with CUDA out of memmory")
                baseline_failed = True
                break
            else:
                print(f"An unexpected error occurred: {e}")
                baseline_failed = True
                break

    # --- METRIC CALCULATION ---
    print("\n--- Calculating Metrics ---")

    clip_score_mine = calculate_average_clip_score(output_dir_mine, test_prompts)

    clip_score_baseline = 0.0
    if not baseline_failed:
        clip_score_baseline = calculate_average_clip_score(output_dir_baseline, test_prompts)

    ssim_score = test_reproducibility(my_engine, "a test prompt for reproducibility", seed=seed)

    # --- FINAL REPORT ---
    avg_time_mine = sum(my_engine_times) / len(my_engine_times) if my_engine_times else 0
    peak_vram_mine = max(my_engine_vrams) if my_engine_vrams else 0
    avg_time_baseline = sum(baseline_times) / len(baseline_times) if baseline_times else 0
    peak_vram_baseline = max(baseline_vrams) if baseline_vrams else 0

    print("\n\n--- EVALUATION REPORT ---")
    print("---------------------------------")
    print("PERFORMANCE METRICS:")
    print(f"Avg. Inference Time (Custom Engine): {avg_time_mine:.2f}s")
    print(f"Peak VRAM Usage (Custom Engine):     {peak_vram_mine:.2f} MB")

    if baseline_failed:
        print(f"Avg. Inference Time (Baseline):   N/A (Crashed with OOM)")
        print(f"Peak VRAM Usage (Baseline):       N/A (Crashed with OOM)")
    else:
        print(f"Avg. Inference Time (Baseline):    {avg_time_baseline:.2f}s")
        print(f"Peak VRAM Usage (Baseline):        {peak_vram_baseline:.2f} MB")
    print("---------------------------------")
    print("QUALITY METRICS:")
    print(f"CLIP Score (Custom Engine):   {clip_score_mine:.4f} (Higher is better)")

    if baseline_failed:
        print(f"CLIP Score (Baseline):      N/A (Crashed with OOM)")
    else:
        print(f"CLIP Score (Baseline):      {clip_score_baseline:.4f}")

    print(f"Reproducibility (SSIM):     {ssim_score:.4f} (Should be 1.0)")
    print("---------------------------------")
    if not baseline_failed:
        print("For FID Score, please run the following command in your terminal:")
        print("pip install torch-fidelity")
        print(f"fidelity --gpu 0 --fid --input1 {output_dir_mine} --input2 {output_dir_baseline}")
        print("---------------------------------")


if __name__ == "__main__":
    main()
