import torch
from diffusers import UNet2DConditionModel, AutoencoderKL, PNDMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
import time
from PIL import Image
import safetensors.torch
import os
from typing import Optional, Tuple, Dict, Any
import gc


class StableDiffusionEngine:
    """
    A memory-efficient Stable Diffusion engine following load-use-unload pattern.
    Models are loaded only when needed and unloaded immediately after use.
    """
    def __init__(
            self,
            model_id: str = "sd-legacy/stable-diffusion-v1-5",
            device: str = "cuda",
            dtype: torch.dtype = torch.float32
    ):
        self.model_id = model_id
        self.device = device
        self.dtype = dtype

        # State tracking
        self.current_lora_path = None
        self.current_lora_alpha = 1.0
        self.current_ti_path = None
        self.current_trigger_word = None

        # Performance tracking
        self.last_inference_time = 0
        self.peak_vram_usage = 0

    def get_vram_usage(self) -> float:
        """Get current VRAM usage in MB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated(self.device) / (1024 * 1024)
        return 0.0

    def _report_vram(self, label: str):
        """Internal VRAM reporting."""
        vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
        print(f"VRAM check at '{label}': {vram_mb:.2f} MB")

    def _load_textual_inversion(self, tokenizer, text_encoder, ti_path: str, trigger_word: Optional[str] = None) -> \
            Tuple[bool, Optional[str]]:
        """Load Textual Inversion embeddings into text encoder."""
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

            # Format 2: Nested format with string_to_param
            elif 'string_to_param' in ti_state_dict:
                print("Detected string_to_param format")
                string_to_param = ti_state_dict['string_to_param']
                if isinstance(string_to_param, dict):
                    if trigger_word and trigger_word in string_to_param:
                        embedding = string_to_param[trigger_word]
                        actual_trigger_word = trigger_word
                    elif len(string_to_param) > 0:
                        actual_trigger_word = list(string_to_param.keys())[0]
                        embedding = string_to_param[actual_trigger_word]

            # Format 3: Check for 'emb_params'
            elif 'emb_params' in ti_state_dict:
                print("Detected emb_params format")
                embedding = ti_state_dict['emb_params']
                actual_trigger_word = trigger_word or '<ti_embedding>'

            if embedding is None:
                print("No suitable embedding tensor found")
                return False, actual_trigger_word

            # Ensure correct shape - should be [num_vectors, embedding_dim]
            if len(embedding.shape) == 1:
                embedding = embedding.unsqueeze(0)
            elif len(embedding.shape) > 2:
                # Flatten extra dimensions
                while len(embedding.shape) > 2:
                    embedding = embedding[0]

            # Validate embedding dimension matches text encoder
            expected_dim = text_encoder.text_model.embeddings.token_embedding.weight.shape[1]
            if embedding.shape[-1] != expected_dim:
                print(f"ERROR: Embedding dimension mismatch. Expected {expected_dim}, got {embedding.shape[-1]}")
                return False, actual_trigger_word

            # For multi-vector embeddings, use only the first vector for simplicity
            # (Full multi-vector support would require more complex handling)
            embedding_to_use = embedding[0] if len(embedding.shape) == 2 else embedding

            # Validate trigger word doesn't conflict with existing tokens
            if actual_trigger_word is None:
                # Generate a unique trigger word
                base_name = '<ti_embedding>'
                counter = 0
                actual_trigger_word = base_name
                while actual_trigger_word in tokenizer.get_vocab():
                    counter += 1
                    actual_trigger_word = f'{base_name}_{counter}'
                print(f"Auto-generated unique trigger word: '{actual_trigger_word}'")
            else:
                # Check if trigger word already exists
                if actual_trigger_word in tokenizer.get_vocab():
                    print(f"WARNING: Trigger word '{actual_trigger_word}' already exists in vocabulary")
                    print(f"This will overwrite the existing token embedding!")

            # Add token to tokenizer
            num_added = tokenizer.add_tokens([actual_trigger_word])
            if num_added > 0:
                text_encoder.resize_token_embeddings(len(tokenizer))

            token_id = tokenizer.convert_tokens_to_ids(actual_trigger_word)

            # Validate token_id
            if token_id == tokenizer.unk_token_id:
                print(f"ERROR: Failed to add trigger word '{actual_trigger_word}'")
                return False, actual_trigger_word

            # Set embedding
            with torch.no_grad():
                text_encoder.text_model.embeddings.token_embedding.weight[token_id] = embedding_to_use.to(
                    text_encoder.text_model.embeddings.token_embedding.weight.device,
                    dtype=text_encoder.text_model.embeddings.token_embedding.weight.dtype
                )

            print(f"Successfully loaded Textual Inversion: '{actual_trigger_word}' (dim={embedding_to_use.shape[0]})")
            return True, actual_trigger_word

        except Exception as e:
            print(f"Failed to load Textual Inversion: {e}")
            import traceback
            traceback.print_exc()
            return False, trigger_word

    def _apply_lora_to_model(self, model, lora_state_dict: Dict, alpha: float = 1.0,
                             prefix: str = "lora_unet_") -> bool:
        """Apply LoRA weights to a model."""
        print(f"Applying LoRA weights with prefix '{prefix}' and alpha={alpha}...")

        # Track which model params have been modified to prevent duplicates
        applied_params = set()
        applied_count = 0

        # Group LoRA weights by layer
        lora_layers = {}
        for key, value in lora_state_dict.items():
            if not key.startswith(prefix):
                continue

            # Extract base name and type
            clean_key = key[len(prefix):]
            if ".lora_down.weight" in clean_key:
                base_name = clean_key.replace(".lora_down.weight", "")
                lora_type = "down"
            elif ".lora_up.weight" in clean_key:
                base_name = clean_key.replace(".lora_up.weight", "")
                lora_type = "up"
            elif ".alpha" in clean_key:
                # Some LoRA files include alpha values
                continue
            else:
                continue

            if base_name not in lora_layers:
                lora_layers[base_name] = {}
            lora_layers[base_name][lora_type] = value

        print(f"Found {len(lora_layers)} LoRA layer pairs")

        # Debug: Print first few LoRA names
        if lora_layers:
            print(f"Sample LoRA names: {list(lora_layers.keys())[:3]}")

        model_state_dict = dict(model.named_parameters())

        # Debug: Print first few model param names
        print(f"Sample model param names: {list(model_state_dict.keys())[:3]}")

        for lora_name, lora_weights in lora_layers.items():
            if "down" not in lora_weights or "up" not in lora_weights:
                continue

            lora_down = lora_weights["down"]  # Shape: [rank, in_dim] or [rank, in_dim, 1, 1]
            lora_up = lora_weights["up"]  # Shape: [out_dim, rank] or [out_dim, rank, 1, 1]

            # Convert lora naming to model naming - try multiple strategies
            target_param = None
            target_name = None

            # Strategy 1: Direct replacement of underscores with dots
            param_name = lora_name.replace("_", ".") + ".weight"
            if param_name in model_state_dict:
                target_param = model_state_dict[param_name]
                target_name = param_name

            # Strategy 2: Try without .weight suffix
            if target_param is None:
                param_name_no_weight = lora_name.replace("_", ".")
                if param_name_no_weight in model_state_dict:
                    target_param = model_state_dict[param_name_no_weight]
                    target_name = param_name_no_weight

            # Strategy 3: Fuzzy matching - find best match based on name similarity
            if target_param is None:
                lora_parts = lora_name.replace("_", ".").split(".")

                best_match = None
                best_match_score = 0

                for model_param_name in model_state_dict.keys():
                    model_parts = model_param_name.split(".")

                    # Count matching consecutive parts
                    match_score = 0
                    for i, lora_part in enumerate(lora_parts):
                        if lora_part in model_parts:
                            match_score += 1

                    # Require at least 70% of parts to match
                    if match_score > best_match_score and match_score >= len(lora_parts) * 0.7:
                        best_match_score = match_score
                        best_match = model_param_name

                if best_match:
                    target_param = model_state_dict[best_match]
                    target_name = best_match

            # Skip if already applied to prevent duplicates
            if target_name and target_name in applied_params:
                continue

            if target_param is not None:
                try:
                    lora_down_tensor = lora_down.to(target_param.device, dtype=target_param.dtype)
                    lora_up_tensor = lora_up.to(target_param.device, dtype=target_param.dtype)

                    # Handle different tensor shapes
                    # Conv layers: [out_channels, in_channels, kernel_h, kernel_w]
                    # Linear layers: [out_features, in_features]

                    is_conv = len(target_param.shape) == 4

                    # Normalize LoRA tensors to 2D
                    if len(lora_down_tensor.shape) == 4:
                        if lora_down_tensor.shape[2:] == (1, 1):
                            lora_down_tensor = lora_down_tensor.squeeze(-1).squeeze(-1)
                        else:
                            print(f"Unexpected Conv LoRA shape for {target_name}: {lora_down_tensor.shape}")
                            continue

                    if len(lora_up_tensor.shape) == 4:
                        if lora_up_tensor.shape[2:] == (1, 1):
                            lora_up_tensor = lora_up_tensor.squeeze(-1).squeeze(-1)
                        else:
                            print(f"Unexpected Conv LoRA shape for {target_name}: {lora_up_tensor.shape}")
                            continue

                    # Validate LoRA dimensions
                    # lora_down: [rank, in_features]
                    # lora_up: [out_features, rank]
                    # Requirement: lora_up.shape[1] == lora_down.shape[0] (rank must match)

                    if len(lora_down_tensor.shape) != 2 or len(lora_up_tensor.shape) != 2:
                        if applied_count < 3:
                            print(
                                f"Non-2D LoRA tensors for {target_name}: down={lora_down_tensor.shape}, up={lora_up_tensor.shape}")
                        continue

                    rank = lora_down_tensor.shape[0]
                    if lora_up_tensor.shape[1] != rank:
                        if applied_count < 3:
                            print(
                                f"Rank mismatch for {target_name}: down rank={rank}, up rank={lora_up_tensor.shape[1]}")
                        continue

                    # Validate dimensions match target parameter
                    expected_shape = target_param.shape[:2] if is_conv else target_param.shape
                    lora_out_dim = lora_up_tensor.shape[0]
                    lora_in_dim = lora_down_tensor.shape[1]

                    if (lora_out_dim, lora_in_dim) != expected_shape:
                        if applied_count < 3:
                            print(
                                f"Dimension mismatch for {target_name}: LoRA ({lora_out_dim}, {lora_in_dim}) vs Target {expected_shape}")
                        continue

                    # Compute LoRA delta: W' = W + alpha * (up @ down)
                    # Correct formula: delta = alpha * (lora_up @ lora_down)
                    # Where lora_up: [out_dim, rank], lora_down: [rank, in_dim]
                    # Result: [out_dim, in_dim]
                    lora_delta = alpha * (lora_up_tensor @ lora_down_tensor)

                    # Reshape if needed for conv layers
                    if is_conv and len(lora_delta.shape) == 2:
                        lora_delta = lora_delta.unsqueeze(-1).unsqueeze(-1)

                    # Final shape validation
                    if lora_delta.shape != target_param.shape:
                        if applied_count < 3:
                            print(
                                f"Final shape mismatch for {target_name}: delta {lora_delta.shape} vs param {target_param.shape}")
                        continue

                    # Apply LoRA delta to parameter
                    with torch.no_grad():
                        target_param.data.add_(lora_delta)

                    applied_params.add(target_name)
                    applied_count += 1

                    if applied_count <= 5:  # Show first few successful applications
                        print(f"  ✓ Applied to {target_name} (rank={rank}, alpha={alpha})")

                except Exception as e:
                    if applied_count < 3:
                        print(f"  ✗ Failed for {target_name}: {e}")
                    continue
            else:
                if applied_count < 3:  # Debug first few mismatches
                    print(f"  ? No match found for LoRA layer: {lora_name}")

        print(f"Successfully applied LoRA to {applied_count} unique layers")
        return applied_count > 0

    def set_lora(self, lora_path: str, alpha: float = 1.0) -> bool:
        """Set the LoRA to be applied during generation."""
        if not os.path.exists(lora_path):
            print(f"LoRA file not found: {lora_path}")
            return False

        self.current_lora_path = lora_path
        self.current_lora_alpha = alpha
        print(f"LoRA set: {lora_path} with alpha {alpha}")
        return True

    def set_textual_inversion(self, ti_path: str, trigger_word: Optional[str] = None) -> Tuple[bool, Optional[str]]:
        """Set the Textual Inversion to be applied during generation."""
        if not os.path.exists(ti_path):
            print(f"Textual Inversion file not found: {ti_path}")
            return False, None

        self.current_ti_path = ti_path
        self.current_trigger_word = trigger_word
        print(f"Textual Inversion set: {ti_path}")
        return True, trigger_word

    def generate_image(
            self,
            prompt: str,
            negative_prompt: str = "",
            num_inference_steps: int = 30,
            guidance_scale: float = 7.5,
            seed: int = 42,
            width: int = 512,
            height: int = 512
    ) -> Tuple[Optional[Image.Image], Dict[str, Any]]:
        """
        Generate an image following the load-use-unload pattern.
        """
        print("--- Starting Image Generation ---")
        start_time = time.time()
        torch.cuda.reset_peak_memory_stats(self.device)

        try:
            # --- STEP 1: TEXT ENCODING ---
            print("Step 1: Loading Text Encoder...")
            tokenizer = CLIPTokenizer.from_pretrained(self.model_id, subfolder="tokenizer")
            text_encoder = CLIPTextModel.from_pretrained(
                self.model_id, subfolder="text_encoder", torch_dtype=self.dtype
            ).to(self.device)

            # Load Textual Inversion if specified
            ti_loaded = False
            actual_trigger_word = None

            if self.current_ti_path:
                ti_loaded, actual_trigger_word = self._load_textual_inversion(
                    tokenizer, text_encoder, self.current_ti_path, self.current_trigger_word
                )
                if ti_loaded and actual_trigger_word and actual_trigger_word not in prompt:
                    print(f"Note: Trigger word '{actual_trigger_word}' not found in prompt")

            # Apply text encoder LoRA if available
            te_lora_applied = False
            if self.current_lora_path:
                try:
                    lora_state_dict = safetensors.torch.load_file(self.current_lora_path, device="cpu")
                    te_lora_applied = self._apply_lora_to_model(
                        text_encoder, lora_state_dict, self.current_lora_alpha, "lora_te_"
                    )
                    if te_lora_applied:
                        print("Text encoder LoRA applied successfully")
                except Exception as e:
                    print(f"Text encoder LoRA failed: {e}")

            self._report_vram("Text Encoder Loaded")

            # Encode text
            text_input = tokenizer(
                [prompt], padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True, return_tensors="pt"
            )
            uncond_input = tokenizer(
                [negative_prompt], padding="max_length",
                max_length=tokenizer.model_max_length,
                return_tensors="pt"
            )

            with torch.no_grad():
                prompt_embeds = text_encoder(text_input.input_ids.to(self.device))[0]
                uncond_embeds = text_encoder(uncond_input.input_ids.to(self.device))[0]

            text_embeddings = torch.cat([uncond_embeds, prompt_embeds])

            # Unload text encoder immediately
            del text_encoder, tokenizer
            torch.cuda.empty_cache()
            print("Step 1: Complete.")

            # --- STEP 2: IMAGE DENOISING (UNET) ---
            print("\nStep 2: Loading UNet...")
            unet = UNet2DConditionModel.from_pretrained(
                self.model_id, subfolder="unet", torch_dtype=self.dtype
            ).to(self.device)

            # Apply UNet LoRA if available
            unet_lora_applied = False
            if self.current_lora_path:
                try:
                    unet.load_lora_adapter("lora", weight_name="arcane_offset.safetensors", prefix="lora_unet_")
                    '''
                    lora_state_dict = safetensors.torch.load_file(self.current_lora_path, device="cpu")
                    unet_lora_applied = self._apply_lora_to_model(
                        unet, lora_state_dict, self.current_lora_alpha, "lora_unet_"
                    )
                    if unet_lora_applied:
                    '''
                    print("UNet LoRA applied successfully")
                except Exception as e:
                    print(f"UNet LoRA failed: {e}")

            scheduler = PNDMScheduler.from_pretrained(self.model_id, subfolder="scheduler")
            self._report_vram("UNet Loaded")

            # Setup generator
            generator = None
            if seed is not None:
                generator = torch.Generator(self.device).manual_seed(seed)

            # Prepare latents
            latents = torch.randn(
                (1, unet.config.in_channels, height // 8, width // 8),
                generator=generator, device=self.device, dtype=self.dtype
            )

            scheduler.set_timesteps(num_inference_steps, device=self.device)
            latents = latents * scheduler.init_noise_sigma

            print("Performing denoising loop...")
            # Denoising loop
            for i, t in enumerate(scheduler.timesteps):
                latent_model_input = torch.cat([latents] * 2)
                latent_model_input = scheduler.scale_model_input(latent_model_input, t)

                with torch.no_grad():
                    noise_pred = unet(
                        latent_model_input, t, encoder_hidden_states=text_embeddings
                    ).sample

                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
                latents = scheduler.step(noise_pred, t, latents).prev_sample

                if (i + 1) % 10 == 0:
                    print(f"Denoising step {i + 1}/{num_inference_steps}")

            # Unload UNet immediately
            del unet, scheduler
            torch.cuda.empty_cache()
            print("Step 2: Complete.")

            # --- STEP 3: IMAGE DECODING (VAE) ---
            print("\nStep 3: Loading VAE...")
            vae = AutoencoderKL.from_pretrained(
                self.model_id, subfolder="vae", torch_dtype=self.dtype
            ).to(self.device)
            self._report_vram("VAE Loaded")

            # Decode latents
            latents = 1 / vae.config.scaling_factor * latents
            with torch.no_grad():
                image = vae.decode(latents).sample

            # Unload VAE immediately
            del vae
            torch.cuda.empty_cache()
            print("Step 3: Complete.")

            # Post-process image
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(0, 2, 3, 1).numpy()
            image = (image[0] * 255).round().astype("uint8")
            pil_image = Image.fromarray(image)

            # Calculate performance metrics
            end_time = time.time()
            self.last_inference_time = end_time - start_time
            self.peak_vram_usage = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)

            metadata = {
                'inference_time': self.last_inference_time,
                'peak_vram_mb': self.peak_vram_usage,
                'prompt': prompt,
                'negative_prompt': negative_prompt,
                'num_inference_steps': num_inference_steps,
                'guidance_scale': guidance_scale,
                'seed': seed,
                'width': width,
                'height': height,
                # lora_applied': te_lora_applied or unet_lora_applied,
                'textual_inversion_applied': ti_loaded,
                'trigger_word': actual_trigger_word,
                'lora_path': self.current_lora_path,
                'textual_inversion_path': self.current_ti_path
            }

            print(f"\n--- Final Performance Report ---")
            print(f"Inference Time: {self.last_inference_time:.2f} seconds")
            print(f"Peak VRAM Usage: {self.peak_vram_usage:.2f} MB")
            # if self.current_lora_path:
            # print(f"LoRA Status: {'Applied' if (te_lora_applied or unet_lora_applied) else 'Failed'}")
            if self.current_ti_path:
                print(f"Textual Inversion Status: {'Applied' if ti_loaded else 'Failed'}")
                if ti_loaded and actual_trigger_word:
                    print(f"  - Trigger word: '{actual_trigger_word}'")

            return pil_image, metadata

        except Exception as e:
            print(f"Image generation failed: {e}")
            import traceback
            traceback.print_exc()
            return None, {'error': str(e)}

    def get_status(self) -> Dict[str, Any]:
        """Get current engine status."""
        return {
            'current_lora': self.current_lora_path,
            'lora_alpha': self.current_lora_alpha,
            'current_textual_inversion': self.current_ti_path,
            'trigger_word': self.current_trigger_word,
            'last_inference_time': self.last_inference_time,
            'current_vram_mb': self.get_vram_usage(),
            'peak_vram_mb': self.peak_vram_usage,
            'device': self.device,
            'dtype': str(self.dtype),
            'model_id': self.model_id
        }

    def clear_enhancements(self):
        """Clear all LoRA and Textual Inversion settings."""
        self.current_lora_path = None
        self.current_lora_alpha = 1.0
        self.current_ti_path = None
        self.current_trigger_word = None
        print("All enhancements cleared")


# Example usage and CLI interface
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Memory-efficient Stable Diffusion Engine")
    parser.add_argument("prompt", type=str, help="Text prompt for image generation")
    parser.add_argument("--lora_path", type=str, help="Path to LoRA file")
    parser.add_argument("--lora_alpha", type=float, default=1.0, help="LoRA strength")
    parser.add_argument("--ti_path", type=str, help="Path to Textual Inversion file")
    parser.add_argument("--trigger_word", type=str, help="Textual Inversion trigger word")
    parser.add_argument("--steps", type=int, default=50, help="Number of inference steps")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--output", type=str, default="engine_output.png", help="Output filename")

    args = parser.parse_args()

    # Initialize engine
    engine = StableDiffusionEngine()

    # Set LoRA if specified
    if args.lora_path:
        engine.set_lora(args.lora_path, args.lora_alpha)

    # Set Textual Inversion if specified
    if args.ti_path:
        engine.set_textual_inversion(args.ti_path, args.trigger_word)

    # Generate image
    image, metadata = engine.generate_image(
        args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed
    )

    if image:
        image.save(args.output)
        print(f"Image saved as {args.output}")
    else:
        print("Image generation failed")
        if 'error' in metadata:
            print(f"Error: {metadata['error']}")

'''
LoRA set: lora/arcane_offset.safetensors with alpha 1.0
Textual Inversion set: textual_inversion/rustle.pt
--- Starting Image Generation ---
Step 1: Loading Text Encoder...
`torch_dtype` is deprecated! Use `dtype` instead!
Loading Textual Inversion from 'textual_inversion/rustle.pt'...
Detected string_to_param format
Successfully loaded Textual Inversion: '*'
Note: Trigger word '*' not found in prompt
Applying LoRA weights to model...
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
Applying LoRA weights to model...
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
VRAM check at 'UNet Loaded': 3417.43 MB
Performing denoising loop...
Denoising step 10/30
Denoising step 20/30
Denoising step 30/30
Step 2: Complete.

Step 3: Loading VAE...
VRAM check at 'VAE Loaded': 3683.71 MB
Step 3: Complete.

--- Final Performance Report ---
Inference Time: 106.66 seconds
Peak VRAM Usage: 3683.71 MB
LoRA Status: Applied
Textual Inversion Status: Applied
  - Trigger word: '*'
Image saved as result.png
'''
