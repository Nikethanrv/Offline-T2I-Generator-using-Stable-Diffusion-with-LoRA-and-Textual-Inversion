import argparse
import torch
from diffusers import UNet2DConditionModel, AutoencoderKL, PNDMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
import time
from PIL import Image
import safetensors.torch
import os
import re


def report_vram(label):
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(f"VRAM check at '{label}': {peak_vram_mb:.2f} MB")


def load_textual_inversion(tokenizer, text_encoder, ti_path, trigger_word=None):
    """
    Load Textual Inversion embeddings and add them to the tokenizer and text encoder.
    """
    print(f"Loading Textual Inversion from '{ti_path}'...")

    try:
        # Load the textual inversion file
        if ti_path.endswith('.safetensors'):
            ti_state_dict = safetensors.torch.load_file(ti_path, device="cpu")
        elif ti_path.endswith('.pt') or ti_path.endswith('.bin'):
            ti_state_dict = torch.load(ti_path, map_location="cpu")
        else:
            print(f"Unsupported file format for Textual Inversion: {ti_path}")
            return False, None

        print(f"Loaded textual inversion with {len(ti_state_dict)} items")
        print(f"Available keys: {list(ti_state_dict.keys())}")

        # Handle different textual inversion formats
        embedding = None
        actual_trigger_word = trigger_word

        # Format 1: Direct embedding dictionary (key -> tensor)
        if any(isinstance(v, torch.Tensor) and len(v.shape) >= 1 for v in ti_state_dict.values()):
            print("Detected direct embedding format")
            for key, value in ti_state_dict.items():
                if isinstance(value, torch.Tensor) and len(value.shape) >= 1:
                    if trigger_word is None or key == trigger_word:
                        embedding = value
                        actual_trigger_word = key
                        break

        # Format 2: Nested format with string_to_param or similar
        elif 'string_to_param' in ti_state_dict:
            print("Detected string_to_param format")
            string_to_param = ti_state_dict['string_to_param']
            if isinstance(string_to_param, dict):
                if trigger_word and trigger_word in string_to_param:
                    embedding = string_to_param[trigger_word]
                    actual_trigger_word = trigger_word
                elif len(string_to_param) > 0:
                    # Use first available embedding
                    actual_trigger_word = list(string_to_param.keys())[0]
                    embedding = string_to_param[actual_trigger_word]

        # Format 3: Check for 'emb_params' or similar keys
        elif 'emb_params' in ti_state_dict:
            print("Detected emb_params format")
            embedding = ti_state_dict['emb_params']
            actual_trigger_word = trigger_word or 'embedding'

        # Format 4: Look for tensor values in nested structure
        else:
            print("Searching for tensor embeddings in nested structure...")
            for key, value in ti_state_dict.items():
                if isinstance(value, dict):
                    for subkey, subvalue in value.items():
                        if isinstance(subvalue, torch.Tensor) and len(subvalue.shape) >= 1:
                            embedding = subvalue
                            actual_trigger_word = trigger_word or subkey
                            print(f"Found embedding in {key}.{subkey}")
                            break
                    if embedding is not None:
                        break

        if embedding is None:
            print("No suitable embedding tensor found in the file")
            return False, actual_trigger_word

        # Ensure embedding has correct shape
        if len(embedding.shape) == 1:
            embedding = embedding.unsqueeze(0)  # Add batch dimension if needed
        elif len(embedding.shape) > 2:
            # If more than 2D, take the first element
            while len(embedding.shape) > 2:
                embedding = embedding[0]

        print(f"Using trigger word: '{actual_trigger_word}'")
        print(f"Embedding shape: {embedding.shape}")

        # Add new token to tokenizer
        tokenizer.add_tokens([actual_trigger_word])

        # Resize text encoder embeddings to accommodate new token
        text_encoder.resize_token_embeddings(len(tokenizer))

        # Get the token ID for the new token
        token_id = tokenizer.convert_tokens_to_ids([actual_trigger_word])[0]
        print(f"Added token '{actual_trigger_word}' with ID: {token_id}")

        # Set the embedding for the new token
        with torch.no_grad():
            # Handle different embedding shapes
            if len(embedding.shape) == 2:
                # If 2D, use the first row
                embedding_to_use = embedding[0]
            else:
                embedding_to_use = embedding

            text_encoder.text_model.embeddings.token_embedding.weight[token_id] = embedding_to_use.to(
                text_encoder.text_model.embeddings.token_embedding.weight.device,
                dtype=text_encoder.text_model.embeddings.token_embedding.weight.dtype
            )

        print(f"Successfully loaded Textual Inversion: '{actual_trigger_word}'")
        return True, actual_trigger_word

    except Exception as e:
        print(f"Failed to load Textual Inversion: {e}")
        import traceback
        print(f"Detailed error: {traceback.format_exc()}")
        return False, trigger_word


def apply_lora_to_model(model, lora_state_dict, alpha=1.0, prefix="lora_unet_"):
    """
    Directly apply LoRA weights to model parameters by merging them.
    This bypasses the diffusers LoRA system entirely.
    """
    print(f"Applying LoRA weights directly to model parameters...")

    # Group LoRA weights by layer
    lora_layers = {}
    applied_count = 0

    for key, value in lora_state_dict.items():
        if not key.startswith(prefix):
            continue

        # Remove prefix and parse the key
        clean_key = key[len(prefix):]

        # Extract the base layer name and LoRA type
        if ".lora_down.weight" in clean_key:
            base_name = clean_key.replace(".lora_down.weight", "")
            lora_type = "down"
        elif ".lora_up.weight" in clean_key:
            base_name = clean_key.replace(".lora_up.weight", "")
            lora_type = "up"
        else:
            continue

        # Store in grouped structure
        if base_name not in lora_layers:
            lora_layers[base_name] = {}
        lora_layers[base_name][lora_type] = value

    print(f"Found {len(lora_layers)} LoRA layer pairs")

    # Apply LoRA to model parameters
    model_state_dict = dict(model.named_parameters())

    for lora_name, lora_weights in lora_layers.items():
        if "down" not in lora_weights or "up" not in lora_weights:
            continue  # Need both down and up weights

        # Convert LoRA layer name to model parameter name
        # Example: "down_blocks_0_attentions_0_proj_in" -> "down_blocks.0.attentions.0.proj_in.weight"
        param_name = lora_name.replace("_", ".") + ".weight"

        # Try different possible parameter names
        possible_names = [
            param_name,
            lora_name.replace("_", ".") + ".weight",
            # Handle attention layers specifically
            param_name.replace(".proj.in.", ".proj_in."),
            param_name.replace(".proj.out.", ".proj_out."),
            # Handle different naming conventions
            param_name.replace("transformer.blocks", "transformer_blocks"),
            param_name.replace(".to.q.", ".to_q."),
            param_name.replace(".to.k.", ".to_k."),
            param_name.replace(".to.v.", ".to_v."),
            param_name.replace(".to.out.0.", ".to_out.0."),
        ]

        # Find matching parameter in model
        target_param = None
        target_name = None

        for possible_name in possible_names:
            if possible_name in model_state_dict:
                target_param = model_state_dict[possible_name]
                target_name = possible_name
                break

        if target_param is None:
            # Try partial matching
            for model_param_name, model_param in model_state_dict.items():
                # Extract key parts for matching
                lora_parts = set(lora_name.replace("_", ".").split("."))
                model_parts = set(model_param_name.replace("_", ".").split("."))

                # Check if most parts match
                if len(lora_parts.intersection(model_parts)) >= len(lora_parts) - 1:
                    target_param = model_param
                    target_name = model_param_name
                    break

        if target_param is not None:
            try:
                lora_down = lora_weights["down"].to(target_param.device, dtype=target_param.dtype)
                lora_up = lora_weights["up"].to(target_param.device, dtype=target_param.dtype)

                # Compute LoRA delta: up @ down
                if len(lora_down.shape) == 4:  # Conv layer
                    lora_delta = torch.nn.functional.conv2d(
                        lora_down.permute(1, 0, 2, 3),
                        lora_up.unsqueeze(-1).unsqueeze(-1)
                    ).permute(1, 0, 2, 3)
                else:  # Linear layer
                    lora_delta = lora_up @ lora_down

                # Apply with alpha scaling
                lora_delta = lora_delta * alpha

                # Add to original weights
                with torch.no_grad():
                    target_param.data += lora_delta

                applied_count += 1
                if applied_count <= 5:  # Show first few for debugging
                    print(f"Applied LoRA to {target_name} (shape: {lora_delta.shape})")

            except Exception as e:
                if applied_count <= 5:
                    print(f"Failed to apply LoRA to {target_name}: {e}")
                continue

    print(f"Successfully applied LoRA to {applied_count} layers")
    return applied_count > 0


def main():
    parser = argparse.ArgumentParser(
        description="Generate an image with direct LoRA weight merging and Textual Inversion support.")
    parser.add_argument("prompt", type=str, help="The text prompt to generate an image from.")
    parser.add_argument("--lora_path", type=str, help="Path to the LoRA .safetensors file.")
    parser.add_argument("--lora_alpha", type=float, default=1.0, help="LoRA alpha/strength (default: 1.0)")
    parser.add_argument("--ti_path", type=str, help="Path to the Textual Inversion file (.safetensors, .pt, or .bin)")
    parser.add_argument("--trigger_word", type=str,
                        help="Trigger word for Textual Inversion (auto-detected if not specified)")
    args = parser.parse_args()

    if args.lora_path and not os.path.exists(args.lora_path):
        print(f"Error: LoRA file not found at {args.lora_path}")
        return

    if args.ti_path and not os.path.exists(args.ti_path):
        print(f"Error: Textual Inversion file not found at {args.ti_path}")
        return

    model_id = "runwayml/stable-diffusion-v1-5"
    device = "cuda"
    dtype = torch.float32

    print("--- Starting Direct LoRA + Textual Inversion Pipeline ---")
    if args.lora_path:
        print(f"LoRA file: {args.lora_path}")
        print(f"LoRA alpha: {args.lora_alpha}")
    if args.ti_path:
        print(f"Textual Inversion file: {args.ti_path}")
        print(f"Trigger word: {args.trigger_word or 'auto-detect'}")

    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.time()

    # --- STEP 1: TEXT ENCODING ---
    print("Step 1: Loading Text Encoder...")
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=dtype).to(device)

    # Load Textual Inversion if specified
    ti_loaded = False
    actual_trigger_word = args.trigger_word
    if args.ti_path:
        ti_loaded, actual_trigger_word = load_textual_inversion(tokenizer, text_encoder, args.ti_path,
                                                                args.trigger_word)
        if ti_loaded and actual_trigger_word and actual_trigger_word not in args.prompt:
            print(
                f"Note: Trigger word '{actual_trigger_word}' not found in prompt. Consider adding it for best results.")

    # Apply text encoder LoRA if available
    te_lora_applied = False
    if args.lora_path:
        try:
            lora_state_dict = safetensors.torch.load_file(args.lora_path, device="cpu")
            te_lora_applied = apply_lora_to_model(text_encoder, lora_state_dict, args.lora_alpha, "lora_te_")
            if te_lora_applied:
                print("Text encoder LoRA applied successfully")
        except Exception as e:
            print(f"Text encoder LoRA failed: {e}")

    report_vram("Text Encoder Loaded")

    text_input = tokenizer([args.prompt], padding="max_length", max_length=tokenizer.model_max_length, truncation=True,
                           return_tensors="pt")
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

    # Apply UNet LoRA if available
    unet_lora_applied = False
    if args.lora_path:
        try:
            lora_state_dict = safetensors.torch.load_file(args.lora_path, device="cpu")
            unet_lora_applied = apply_lora_to_model(unet, lora_state_dict, args.lora_alpha, "lora_unet_")
            if unet_lora_applied:
                print("UNet LoRA applied successfully")
        except Exception as e:
            print(f"UNet LoRA failed: {e}")

    scheduler = PNDMScheduler.from_pretrained(model_id, subfolder="scheduler")
    report_vram("UNet and LoRA Loaded")

    num_inference_steps = 50
    guidance_scale = 7.5
    generator = torch.Generator(device).manual_seed(42)
    latents = torch.randn((1, unet.config.in_channels, 512 // 8, 512 // 8), generator=generator, device=device,
                          dtype=dtype)

    scheduler.set_timesteps(num_inference_steps, device=device)
    latents = latents * scheduler.init_noise_sigma

    print("Performing denoising loop...")
    for i, t in enumerate(scheduler.timesteps):
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, t)
        with torch.no_grad():
            noise_pred = unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
        latents = scheduler.step(noise_pred, t, latents).prev_sample

        if (i + 1) % 10 == 0:
            print(f"Denoising step {i + 1}/{num_inference_steps}")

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
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    lora_applied = te_lora_applied or unet_lora_applied

    print("\n--- Final Performance Report ---")
    print(f"Inference Time: {inference_time:.2f} seconds")
    print(f"Peak VRAM Usage: {peak_vram_mb:.2f} MB")
    if args.lora_path:
        print(f"LoRA Status: {'Successfully Applied' if lora_applied else 'Failed to Load'}")
        if lora_applied:
            print(f"  - Text Encoder LoRA: {'Applied' if te_lora_applied else 'Failed'}")
            print(f"  - UNet LoRA: {'Applied' if unet_lora_applied else 'Failed'}")
    if args.ti_path:
        print(f"Textual Inversion Status: {'Successfully Applied' if ti_loaded else 'Failed to Load'}")
        if ti_loaded and actual_trigger_word:
            print(f"  - Trigger word: '{actual_trigger_word}'")

    # Create filename
    suffix_parts = []
    if args.lora_path and lora_applied:
        lora_name = os.path.splitext(os.path.basename(args.lora_path))[0]
        suffix_parts.append(f"lora_{lora_name}_alpha_{args.lora_alpha}")
    if args.ti_path and ti_loaded:
        ti_name = os.path.splitext(os.path.basename(args.ti_path))[0]
        suffix_parts.append(f"ti_{ti_name}")

    suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""
    safe_filename = "direct_" + "".join(c for c in args.prompt if c.isalnum() or c in " ._").rstrip()[
                                :30] + suffix + ".png"
    pil_image.save(safe_filename)
    print(f"Image saved as '{safe_filename}'")
    print("---------------------------------")


if __name__ == "__main__":
    main()


'''
--- Starting Direct LoRA + Textual Inversion Pipeline ---
LoRA file: lora/arcane_offset.safetensors
LoRA alpha: 1.0
Textual Inversion file: textual_inversion/rustle.pt
Trigger word: arcane_woman
Step 1: Loading Text Encoder...
`torch_dtype` is deprecated! Use `dtype` instead!
Loading Textual Inversion from 'textual_inversion/rustle.pt'...
Loaded textual inversion with 6 items
Available keys: ['string_to_token', 'string_to_param', 'name', 'step', 'sd_checkpoint', 'sd_checkpoint_name']
Detected string_to_param format
Using trigger word: '*'
Embedding shape: torch.Size([8, 768])
Added token '*' with ID: 9
Successfully loaded Textual Inversion: '*'
Note: Trigger word '*' not found in prompt. Consider adding it for best results.
Applying LoRA weights directly to model parameters...
Found 72 LoRA layer pairs
Applied LoRA to text_model.encoder.layers.0.mlp.fc1.weight (shape: torch.Size([3072, 768]))
Failed to apply LoRA to text_model.encoder.layers.0.mlp.fc1.weight: The size of tensor a (768) must match the size of tensor b (3072) at non-singleton dimension 1
Applied LoRA to text_model.encoder.layers.0.self_attn.k_proj.weight (shape: torch.Size([768, 768]))
Applied LoRA to text_model.encoder.layers.0.self_attn.k_proj.weight (shape: torch.Size([768, 768]))
Applied LoRA to text_model.encoder.layers.0.self_attn.k_proj.weight (shape: torch.Size([768, 768]))
Applied LoRA to text_model.encoder.layers.0.self_attn.k_proj.weight (shape: torch.Size([768, 768]))
Successfully applied LoRA to 71 layers
Text encoder LoRA applied successfully
VRAM check at 'Text Encoder Loaded': 499.31 MB
Step 1: Complete.

Step 2: Loading UNet...
Applying LoRA weights directly to model parameters...
Found 192 LoRA layer pairs
Failed to apply LoRA to down_blocks.0.attentions.0.proj_in.weight: expected stride to be a single integer value or a list of 4 values to match the convolution dimensions, but got stride=[1, 1]
Failed to apply LoRA to down_blocks.0.attentions.0.proj_in.weight: expected stride to be a single integer value or a list of 4 values to match the convolution dimensions, but got stride=[1, 1]
Applied LoRA to down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight (shape: torch.Size([320, 320]))
Applied LoRA to down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight (shape: torch.Size([320, 320]))
Applied LoRA to down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight (shape: torch.Size([320, 320]))
Applied LoRA to down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight (shape: torch.Size([320, 320]))
Failed to apply LoRA to down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k.weight: The size of tensor a (320) must match the size of tensor b (768) at non-singleton dimension 1
Applied LoRA to down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0.weight (shape: torch.Size([320, 320]))
Successfully applied LoRA to 33 layers
UNet LoRA applied successfully
VRAM check at 'UNet and LoRA Loaded': 3417.43 MB
Performing denoising loop...
Denoising step 10/50
Denoising step 20/50
Denoising step 30/50
Denoising step 40/50
Denoising step 50/50
Step 2: Complete.

Step 3: Loading VAE...
VRAM check at 'VAE Loaded': 3683.71 MB
Step 3: Complete.

--- Final Performance Report ---
Inference Time: 100.16 seconds
Peak VRAM Usage: 3683.71 MB
LoRA Status: Successfully Applied
  - Text Encoder LoRA: Applied
  - UNet LoRA: Applied
Textual Inversion Status: Successfully Applied
  - Trigger word: '*'
Image saved as 'direct_a portrait of arcane woman in _lora_arcane_offset_alpha_1.0_ti_rustle.png'
'''