import torch
from diffusers import UNet2DConditionModel, AutoencoderKL, PNDMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
import time
from PIL import Image
import safetensors.torch
import os
from typing import Optional, Tuple, Dict, Any, Callable
from collections import defaultdict
import re
from safetensors import safe_open


class StableDiffusionEngine:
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
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated(self.device) / (1024 * 1024)
        return 0.0

    def _report_vram(self, label: str):
        vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
        print(f"VRAM check at '{label}': {vram_mb:.2f} MB")

    def clear_enhancements(self):
        self.current_lora_path = None
        self.current_lora_alpha = 1.0
        self.current_ti_path = None
        self.current_trigger_word = None
        print("All enhancements cleared")

    def _load_textual_inversion(self, tokenizer, text_encoder, ti_path: str, trigger_word: Optional[str] = None) -> \
            Tuple[bool, Optional[str]]:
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
                if isinstance(string_to_param, dict) and len(string_to_param) > 0:
                    if trigger_word and trigger_word in string_to_param:
                        embedding = string_to_param[trigger_word]
                        actual_trigger_word = trigger_word
                    else:
                        # Use first available embedding, but allow custom trigger word
                        file_trigger_word = list(string_to_param.keys())[0]
                        embedding = string_to_param[file_trigger_word]
                        actual_trigger_word = trigger_word if trigger_word else file_trigger_word
                        if trigger_word:
                            print(f"Remapping embedding from '{file_trigger_word}' to '{trigger_word}'")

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
                while len(embedding.shape) > 2:
                    embedding = embedding[0]

            # Debug info
            num_vectors = embedding.shape[0] if len(embedding.shape) == 2 else 1
            embedding_dim = embedding.shape[-1]
            print(f"Loaded embedding shape: {embedding.shape}")
            print(f"Number of vectors: {num_vectors}")
            print(f"Embedding dimension: {embedding_dim}")

            # Validate embedding dimension matches text encoder
            expected_dim = text_encoder.text_model.embeddings.token_embedding.weight.shape[1]
            if embedding_dim != expected_dim:
                print(f"ERROR: Embedding dimension mismatch. Expected {expected_dim}, got {embedding_dim}")
                return False, actual_trigger_word

            # PROPER MULTI-VECTOR HANDLING
            if num_vectors > 1:
                print(f"Multi-vector embedding detected ({num_vectors} vectors)")

                # Create tokens: trigger, trigger_1, trigger_2, ... trigger_N-1
                token_names = [actual_trigger_word] + [f"{actual_trigger_word}_{i}" for i in range(1, num_vectors)]

                # Add all tokens to vocabulary
                tokens_to_add = [t for t in token_names if t not in tokenizer.get_vocab()]
                if tokens_to_add:
                    num_added = tokenizer.add_tokens(tokens_to_add)
                    text_encoder.resize_token_embeddings(len(tokenizer))
                    print(f"Added {num_added} new tokens to vocabulary")

                # Get token IDs
                token_ids = [tokenizer.convert_tokens_to_ids(t) for t in token_names]

                # Store the mapping for later use
                if not hasattr(self, 'ti_token_mapping'):
                    self.ti_token_mapping = {}
                self.ti_token_mapping[actual_trigger_word] = token_ids

                # Set embeddings
                embedding_weight = text_encoder.text_model.embeddings.token_embedding.weight
                with torch.no_grad():
                    for i, token_id in enumerate(token_ids):
                        if token_id == tokenizer.unk_token_id:
                            print(f"ERROR: Failed to add token {token_names[i]}")
                            continue
                        embedding_weight[token_id] = embedding[i].to(
                            device=embedding_weight.device,
                            dtype=embedding_weight.dtype
                        )

                print(f"✅ Multi-vector TI loaded: '{actual_trigger_word}' -> {num_vectors} tokens")
                print(f"   Token names: {token_names[:3]}{'...' if num_vectors > 3 else ''}")
                print(f"   First vector norm: {embedding[0].norm().item():.4f}")

            else:
                # Single vector
                embedding_to_use = embedding[0] if len(embedding.shape) == 2 else embedding

                num_added = tokenizer.add_tokens([actual_trigger_word])
                if num_added > 0:
                    text_encoder.resize_token_embeddings(len(tokenizer))

                token_id = tokenizer.convert_tokens_to_ids(actual_trigger_word)
                if token_id == tokenizer.unk_token_id:
                    print(f"ERROR: Failed to add trigger word '{actual_trigger_word}'")
                    return False, None

                with torch.no_grad():
                    text_encoder.text_model.embeddings.token_embedding.weight[token_id] = embedding_to_use.to(
                        text_encoder.text_model.embeddings.token_embedding.weight.device,
                        dtype=text_encoder.text_model.embeddings.token_embedding.weight.dtype
                    )

                print(f"✅ Single-vector TI loaded: '{actual_trigger_word}'")
                print(f"   Embedding norm: {embedding_to_use.norm().item():.4f}")

            return True, actual_trigger_word
        except Exception as e:
            print(f"Failed to load Textual Inversion: {e}")
            import traceback
            traceback.print_exc()
            return False, trigger_word

    def _apply_lora_to_model(self, model, lora_state_dict: Dict, alpha: float = 1.0,
                             prefix: str = "lora_unet_") -> bool:
        print(f"Applying LoRA weights with prefix '{prefix}' and alpha={alpha}...")

        applied_params = set()
        applied_count = 0
        mismatch_count = 0

        '''
        print("\nLora State Dict keys:")
        for key in lora_state_dict.keys():
            print(f"  {key}")
        '''
        lora_layers = {}
        for key, value in lora_state_dict.items():
            if not key.startswith(prefix):
                continue

            clean_key = key[len(prefix):]
            if clean_key.endswith(".lora_down.weight"):
                base_name = clean_key[:-len(".lora_down.weight")]
                lora_type = "down"
            elif clean_key.endswith(".lora_up.weight"):
                base_name = clean_key[:-len(".lora_up.weight")]
                lora_type = "up"
            elif ".alpha" in clean_key:
                continue
            else:
                continue

            if base_name not in lora_layers:
                lora_layers[base_name] = {}
            lora_layers[base_name][lora_type] = value

        print(f"Found {len(lora_layers)} LoRA layer pairs")
        if lora_layers:
            print(f"Sample LoRA layer names: {list(lora_layers.keys())[:5]}")

        model_state_dict = dict(model.named_parameters())
        print(f"Sample model param names: {list(model_state_dict.keys())[:5]}")

        for lora_name, lora_weights in lora_layers.items():
            if "down" not in lora_weights or "up" not in lora_weights:
                continue

            lora_down = lora_weights["down"]
            lora_up = lora_weights["up"]

            target_param = None
            target_name = None

            candidate_name = lora_name.replace("_", ".") + ".weight"
            if candidate_name in model_state_dict:
                target_param = model_state_dict[candidate_name]
                target_name = candidate_name

            if target_param is None:
                candidate_no_weight = lora_name.replace("_", ".")
                if candidate_no_weight in model_state_dict:
                    target_param = model_state_dict[candidate_no_weight]
                    target_name = candidate_no_weight

            if target_param is None:
                lora_parts = lora_name.split("_")
                best_match = None
                best_score = 0
                for model_key in model_state_dict.keys():
                    model_parts = model_key.split(".")
                    common_parts = sum(1 for part in lora_parts if any(part in mp for mp in model_parts))
                    score = common_parts / max(len(lora_parts), len(model_parts))
                    if score > best_score and score >= 0.3:
                        best_score = score
                        best_match = model_key

                if best_match:
                    target_param = model_state_dict[best_match]
                    target_name = best_match

            if target_name in applied_params:
                continue

            if target_param is None:
                mismatch_count += 1
                if mismatch_count <= 10:
                    print(f"  ? No match found for LoRA layer: {lora_name}")
                continue

            try:
                lora_down_tensor = lora_down.to(target_param.device, dtype=target_param.dtype)
                lora_up_tensor = lora_up.to(target_param.device, dtype=target_param.dtype)

                is_conv = (len(target_param.shape) == 4)

                if len(lora_down_tensor.shape) == 4 and lora_down_tensor.shape[2:] == (1, 1):
                    lora_down_tensor = lora_down_tensor.squeeze(-1).squeeze(-1)

                if len(lora_up_tensor.shape) == 4 and lora_up_tensor.shape[2:] == (1, 1):
                    lora_up_tensor = lora_up_tensor.squeeze(-1).squeeze(-1)

                if lora_down_tensor.dim() != 2 or lora_up_tensor.dim() != 2:
                    if applied_count < 10:
                        print(
                            f"Non-2D LoRA tensors for {target_name}: down {lora_down_tensor.shape}, up {lora_up_tensor.shape}")
                    continue

                rank = lora_down_tensor.shape[0]
                if lora_up_tensor.shape[1] != rank:
                    if applied_count < 10:
                        print(f"Rank mismatch for {target_name}: down rank={rank}, up rank={lora_up_tensor.shape[1]}")
                    continue

                expected_shape = target_param.shape[:2] if is_conv else target_param.shape
                lora_out_dim, lora_in_dim = lora_up_tensor.shape[0], lora_down_tensor.shape[1]

                if (lora_out_dim, lora_in_dim) != expected_shape:
                    if applied_count < 10:
                        print(
                            f"Dimension mismatch for {target_name}: LoRA ({lora_out_dim}, {lora_in_dim}) vs param {expected_shape}")
                    continue

                lora_delta = alpha * (lora_up_tensor @ lora_down_tensor)
                if is_conv:
                    lora_delta = lora_delta.unsqueeze(-1).unsqueeze(-1)

                if lora_delta.shape != target_param.shape:
                    if applied_count < 10:
                        print(
                            f"Final shape mismatch for {target_name}: delta {lora_delta.shape} vs param {target_param.shape}")
                    continue

                with torch.no_grad():
                    target_param.data.add_(lora_delta)

                applied_params.add(target_name)
                applied_count += 1

                if applied_count <= 20:
                    print(f"  ✓ Applied to {target_name} (rank={rank}, alpha={alpha})")

            except Exception as e:
                if applied_count < 10:
                    print(f"  ✗ Failed for {target_name}: {e}")

        print(f"Successfully applied LoRA to {applied_count} unique layers")
        return applied_count > 0

    def inspect_lora_metadata(self, lora_path: str):
        print(f"Inspecting: {lora_path}\n")
        print("=" * 60)

        if lora_path.endswith(".safetensors"):
            with safe_open(lora_path, framework="pt", device="cpu") as f:
                metadata = f.metadata()

                if metadata:
                    print("\n METADATA FOUND")
                    print("-" * 60)
                    for key, value in metadata.items():
                        print(f"{key}: {value}")
                else:
                    print("METADATA NOT FOUND")
        else:
            print("LoRA is not a safetensors file.")

    def parse_lora_key_to_unet_key(self, lora_key: str) -> Optional[str]:
        """
        Convert LoRA key format to UNet parameter key format.

        Example:
            'lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight'
            -> 'down_blocks.0.attentions.0.proj_in.weight'

        Args:
            lora_key: LoRA state dict key

        Returns:
            Corresponding UNet parameter key, or None if not a UNet LoRA key
        """
        # Skip non-UNet LoRA keys (e.g., text encoder keys starting with 'lora_te_')
        if not lora_key.startswith('lora_unet_'):
            return None

        # Remove 'lora_unet_' prefix and '.lora_down.weight' or '.lora_up.weight' suffix
        key = lora_key.replace('lora_unet_', '')
        key = key.replace('.lora_down.weight', '')
        key = key.replace('.lora_up.weight', '')

        # Step 1: Replace _N_ or _N$ (where N is digit(s)) with .N. or .N
        # This handles indexing like down_blocks_0 -> down_blocks.0
        key = re.sub(r'_(\d+)_', r'.\1.', key)  # _0_ -> .0.
        key = re.sub(r'_(\d+)$', r'.\1', key)  # _0 at end -> .0

        # Step 2: Handle special patterns
        # attn1_to_k -> attn1.to_k
        key = re.sub(r'(attn\d+)_(to_[qkv])', r'\1.\2', key)

        # attn1_to_out -> attn1.to_out (but preserve the number after)
        key = re.sub(r'(attn\d+)_(to_out)', r'\1.\2', key)

        # to_out_0 -> to_out.0 (handle the trailing number)
        key = re.sub(r'to_out_(\d+)', r'to_out.\1', key)

        # ff_net -> ff.net
        key = key.replace('ff_net', 'ff.net')

        # ff.net_2 -> ff.net.2 (handle trailing number after net)
        key = re.sub(r'\.net_(\d+)', r'.net.\1', key)

        # mid_block_attentions -> mid_block.attentions
        key = key.replace('mid_block_attentions', 'mid_block.attentions')

        # Add .weight at the end
        key = key + '.weight'

        return key

    def group_lora_weights(self, lora_state_dict: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Group LoRA down and up weights by their base parameter name.

        Args:
            lora_state_dict: Dictionary with LoRA weights

        Returns:
            Dictionary mapping UNet parameter names to their lora_down and lora_up weights
        """
        grouped = defaultdict(dict)

        for lora_key, lora_weight in lora_state_dict.items():
            unet_key = self.parse_lora_key_to_unet_key(lora_key)

            if unet_key is None:
                continue

            # Determine if this is lora_down or lora_up
            if '.lora_down.weight' in lora_key:
                grouped[unet_key]['lora_down'] = lora_weight
            elif '.lora_up.weight' in lora_key:
                grouped[unet_key]['lora_up'] = lora_weight

        return dict(grouped)

    def inject_lora_weights(
            self,
            unet,
            lora_state_dict: Dict[str, torch.Tensor],
            alpha: float = 1.0,
            scale: Optional[float] = None,
            inplace: bool = True,
            verbose: bool = False
    ):
        """
        Inject LoRA weights into a UNet model.

        The LoRA weight update formula is:
            W_new = W_original + scale * (lora_up @ lora_down)

        Where scale = alpha / rank if not explicitly provided.

        Args:
            unet: UNet model to inject LoRA weights into
            lora_state_dict: Dictionary containing LoRA weights
            alpha: LoRA alpha parameter (typically 1.0 to 32.0)
            scale: Explicit scale factor. If None, computed as alpha/rank
            inplace: Whether to modify the model in-place or return a copy

        Returns:
            Modified UNet model
        """
        if not inplace:
            import copy
            unet = copy.deepcopy(unet)

        # Group LoRA weights by parameter
        lora_groups = self.group_lora_weights(lora_state_dict)

        print(f"Found {len(lora_groups)} LoRA parameter groups to inject")

        # Debug: show first few mappings
        if len(lora_groups) > 0:
            print("\nFirst 3 key mappings:")
            for i, key in enumerate(list(lora_groups.keys())[:3]):
                print(f"  {i + 1}. {key}")

        injected_count = 0
        skipped_count = 0

        for param_name, lora_pair in lora_groups.items():
            # Check if both lora_down and lora_up exist
            if 'lora_down' not in lora_pair or 'lora_up' not in lora_pair:
                if verbose:
                    print(f"Warning: Incomplete LoRA pair for {param_name}")
                skipped_count += 1
                continue

            lora_down = lora_pair['lora_down']
            lora_up = lora_pair['lora_up']

            # Get the original parameter from UNet
            try:
                # Navigate through the nested attributes
                param = unet
                for attr in param_name.split('.')[:-1]:  # All but 'weight'
                    param = getattr(param, attr)

                original_weight = param.weight
            except AttributeError:
                if verbose:
                    print(f"Warning: Could not find parameter {param_name} in UNet")
                skipped_count += 1
                continue

            # Debug info
            if verbose:
                print(f"\nProcessing: {param_name}")
                print(f"  Original weight shape: {original_weight.shape}")
                print(f"  LoRA down shape: {lora_down.shape}")
                print(f"  LoRA up shape: {lora_up.shape}")
            # Calculate scale if not provided
            # Scale = alpha / rank, where rank is the inner dimension of LoRA matrices
            if scale is None:
                rank = lora_down.shape[0]  # lora_down shape: [rank, in_features]
                current_scale = alpha / rank
            else:
                current_scale = scale

                # Move LoRA weights to same device as original weight
            lora_down = lora_down.to(original_weight.device, dtype=original_weight.dtype)
            lora_up = lora_up.to(original_weight.device, dtype=original_weight.dtype)

            # Check if LoRA weights are in Conv2d format (4D) or Linear format (2D)
            if lora_down.dim() == 4 and lora_up.dim() == 4:
                # LoRA weights are in Conv2d format: [channels, channels, 1, 1]
                # Squeeze to 2D for matrix multiplication
                lora_down_2d = lora_down.squeeze(-1).squeeze(-1)  # [rank, in_features]
                lora_up_2d = lora_up.squeeze(-1).squeeze(-1)  # [out_features, rank]

                if verbose:
                    print(f"  Squeezed LoRA down: {lora_down.shape} -> {lora_down_2d.shape}")
                    print(f"  Squeezed LoRA up: {lora_up.shape} -> {lora_up_2d.shape}")
            else:
                lora_down_2d = lora_down
                lora_up_2d = lora_up

            # Compute LoRA update: lora_up @ lora_down
            # lora_down: [rank, in_features]
            # lora_up: [out_features, rank]
            # Result: [out_features, in_features]
            try:
                lora_weight = lora_up_2d @ lora_down_2d
            except RuntimeError as e:
                print(f"Error multiplying LoRA matrices for {param_name}: {e}")
                print(f"   lora_up shape: {lora_up_2d.shape}, lora_down.shape: {lora_down_2d.shape}")
                skipped_count += 1
                continue

            if verbose:
                print(f"  LoRA weight shape after multiply: {lora_weight.shape}")

            # Handle dimension mismatches (e.g., Conv2d vs Linear layers)
            if original_weight.dim() == 4 and lora_weight.dim() == 2:
                # Conv2d weight: [out_channels, in_channels, kernel_h, kernel_w]
                # LoRA weight: [out_features, in_features]
                # Reshape LoRA to match Conv2d (assuming 1x1 convolution equivalent)
                lora_weight = lora_weight.unsqueeze(-1).unsqueeze(-1)
                print(f"   Reshaped LoRA to 4D: {lora_weight.shape}")

            # Verify shape compatibility
            if original_weight.shape != lora_weight.shape:
                print(f"ERROR: Shape mismatch for {param_name}")
                print(f"  Original weight: {original_weight.shape}")
                print(f"  LoRA weight: {lora_weight.shape}")
                print(f"  LoRA down: {lora_down.shape}")
                print(f"  LoRA up: {lora_up.shape}")
                skipped_count += 1
                continue

            # Apply LoRA update
            try:
                with torch.no_grad():
                    param.weight.add_(lora_weight * current_scale)
                injected_count += 1

                if verbose:
                    print(f"  ✓ Successfully injected")
            except RuntimeError as e:
                print(f"ERROR applying LoRA to {param_name}: {e}")
                skipped_count += 1
                continue

        print(f"\nInjection complete:")
        print(f"  Successfully injected: {injected_count} parameters")
        print(f"  Skipped: {skipped_count} parameters")

        return unet

    '''
    Command-line prompts + args
    '''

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

    def debug_key_parsing(self, lora_state_dict: Dict[str, torch.Tensor], unet) -> None:
        """
        Debug helper to check if LoRA keys map correctly to UNet parameters.
        """
        print("\n=== Debugging Key Parsing ===")

        # Get all UNet parameter names
        unet_params = set()
        for name, _ in unet.named_parameters():
            unet_params.add(name)

        # Test a few LoRA keys
        test_count = 5
        for i, lora_key in enumerate(list(lora_state_dict.keys())[:test_count]):
            if not lora_key.startswith('lora_unet_'):
                continue

            parsed = self.parse_lora_key_to_unet_key(lora_key)
            exists = parsed in unet_params if parsed else False

            print(f"\nLoRA key: {lora_key}")
            print(f"Parsed to: {parsed}")
            print(f"Exists in UNet: {'✓' if exists else '✗'}")

            if not exists and parsed:
                # Try to find similar keys
                similar = [p for p in unet_params if parsed.split('.')[0] in p][:3]
                if similar:
                    print(f"Similar keys in UNet: {similar}")

    # NOW ADD THIS HELPER FUNCTION TO EXPAND TRIGGER WORDS IN PROMPTS
    def _expand_ti_tokens_in_prompt(self, prompt: str) -> str:
        """
        Expands multi-vector textual inversion trigger words in the prompt.
        E.g., "oseaisland" -> "oseaisland oseaisland_1 oseaisland_2 ... oseaisland_39"
        """
        if not hasattr(self, 'ti_token_mapping') or not self.ti_token_mapping:
            return prompt

        expanded_prompt = prompt
        for trigger_word, token_ids in self.ti_token_mapping.items():
            if trigger_word in expanded_prompt:
                # Generate the full token sequence
                token_sequence = trigger_word + " " + " ".join(
                    [f"{trigger_word}_{i}" for i in range(1, len(token_ids))])
                # Replace the trigger word with the full sequence
                expanded_prompt = expanded_prompt.replace(trigger_word, token_sequence)
                print(f"🔄 Expanded '{trigger_word}' to {len(token_ids)} tokens in prompt")

        return expanded_prompt

    def generate_image(
            self,
            prompt: str,
            negative_prompt: str = "",
            num_inference_steps: int = 30,
            guidance_scale: float = 7.5,
            seed: int = 42,
            width: int = 512,
            height: int = 512,
            stop_flag: Optional[Callable[[], bool]] = None
    ) -> Tuple[Optional[Image.Image], Dict[str, Any]]:
        if stop_flag and stop_flag():
            print("Generation interrupted")
            self.clear_enhancements()
            return None, {}

        print("--- Starting Image Generation ---")
        start_time = time.time()
        torch.cuda.reset_peak_memory_stats(self.device)

        try:
            # --- STEP 1: TEXT ENCODING ---
            print("Step 1: Loading Text Encoder...")
            step1_start = time.time()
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

            if self.current_ti_path and ti_loaded:
                prompt = self._expand_ti_tokens_in_prompt(prompt)
                print(f"📝 Expanded prompt: '{prompt[:100]}...' (showing first 100 chars)")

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

            print("\n" + "=" * 60)
            print("DEBUGGING PROMPT TOKENIZATION")
            print("=" * 60)

            # Decode the tokenized prompt to see what was actually tokenized
            token_ids = text_input.input_ids[0].tolist()
            tokens = tokenizer.convert_ids_to_tokens(token_ids)

            print(f"\n🔢 Total tokens in prompt: {len(token_ids)}")
            print(f"🔢 Non-padding tokens: {sum(1 for t in token_ids if t != tokenizer.pad_token_id)}")

            # Check for trigger word
            if actual_trigger_word:
                trigger_found = any(actual_trigger_word in str(t).lower() for t in tokens)
                trigger_token_count = sum(1 for t in tokens if actual_trigger_word in str(t).lower())

                print(f"\n🎯 Looking for trigger word: '{actual_trigger_word}'")
                print(f"{'✅' if trigger_found else '❌'} Trigger word found: {trigger_found}")

                if trigger_found:
                    print(f"📊 Trigger tokens found: {trigger_token_count}")
                    trigger_tokens = [t for t in tokens if actual_trigger_word in str(t).lower()]
                    print(f"🏷️  Trigger tokens: {trigger_tokens[:5]}{'...' if len(trigger_tokens) > 5 else ''}")

                    # Check embedding values
                    trigger_ids = [tokenizer.convert_tokens_to_ids(t) for t in trigger_tokens[:3]]
                    print(f"\n🔍 Checking embedding values (first 3 tokens):")
                    with torch.no_grad():
                        for i, (tok, tid) in enumerate(zip(trigger_tokens[:3], trigger_ids)):
                            emb = text_encoder.text_model.embeddings.token_embedding.weight[tid]
                            emb_norm = emb.norm().item()
                            emb_mean = emb.mean().item()
                            emb_std = emb.std().item()
                            print(f"   Token '{tok}' (ID {tid}):")
                            print(f"      Norm: {emb_norm:.4f}, Mean: {emb_mean:.4f}, Std: {emb_std:.4f}")

                            # Check if it's likely a default/random embedding (bad sign)
                            if emb_norm < 0.1:
                                print(f"      ⚠️  WARNING: Very low norm - embedding might be zeros!")
                            elif emb_norm > 100:
                                print(f"      ⚠️  WARNING: Very high norm - embedding might be corrupted!")
                else:
                    print(f"\n❌ PROBLEM IDENTIFIED:")
                    print(f"   The trigger word '{actual_trigger_word}' is NOT in the tokenized prompt!")
                    print(f"   This means the textual inversion will have NO effect.")
                    print(f"\n💡 Possible causes:")
                    print(f"   1. The prompt doesn't contain the trigger word")
                    print(f"   2. The tokenizer is treating it as multiple subword tokens")
                    print(f"   3. The prompt was truncated and the trigger word was cut off")

                    # Show first and last few tokens
                    print(f"\n📋 First 10 tokens: {tokens[:10]}")
                    print(f"📋 Last 10 tokens: {tokens[-10:]}")

            # Check for truncation
            non_pad_count = sum(1 for t in token_ids if t != tokenizer.pad_token_id)
            if non_pad_count >= tokenizer.model_max_length - 2:  # -2 for BOS/EOS
                print(f"\n⚠️  WARNING: Prompt is at max length and may be truncated!")
                print(f"   Max length: {tokenizer.model_max_length}")
                print(f"   Your tokens: {non_pad_count}")

            print("=" * 60 + "\n")


            with torch.no_grad():
                prompt_embeds = text_encoder(text_input.input_ids.to(self.device))[0]
                uncond_embeds = text_encoder(uncond_input.input_ids.to(self.device))[0]

            text_embeddings = torch.cat([uncond_embeds, prompt_embeds])

            # Unload text encoder immediately
            del text_encoder, tokenizer
            torch.cuda.empty_cache()
            step1_time = time.time() - step1_start
            print("Step 1: Complete.")

            if stop_flag and stop_flag():
                print("Generation interrupted")
                self.clear_enhancements()
                return None, {}

            # --- STEP 2: IMAGE DENOISING (UNET) ---
            print("\nStep 2: Loading UNet...")
            step2_start = time.time()
            unet = UNet2DConditionModel.from_pretrained(
                self.model_id, subfolder="unet", torch_dtype=self.dtype
            ).to(self.device)

            # Apply UNet LoRA if available
            unet_lora_applied = False
            if self.current_lora_path:
                try:
                    self.inspect_lora_metadata(self.current_lora_path)
                    # Test key parsing
                    test_keys = [
                        "lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight",
                        "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_k.lora_down.weight",
                        "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_out_0.lora_down.weight",
                        "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_ff_net_0_proj.lora_up.weight",
                        "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_ff_net_2.lora_up.weight",
                        "lora_unet_mid_block_attentions_0_transformer_blocks_0_attn1_to_q.lora_up.weight",
                        "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight"
                    ]

                    print("Testing key parsing:")
                    for key in test_keys:
                        result = self.parse_lora_key_to_unet_key(key)
                        print(f"{key}")
                        print(f"  -> {result}\n")

                    lora_state_dict = safetensors.torch.load_file(self.current_lora_path, device="cpu")
                    self.debug_key_parsing(lora_state_dict, unet)
                    '''
                    print("\nUNET MODEL PARAMETERS:")
                    for name, param in unet.named_parameters():
                        print(f"{name}: {param.shape}")

                    print("\nLORA STATE DICT KEYS:")
                    for key in lora_state_dict.keys():
                        print(f"  {key}")
                    
                    unet_lora_applied = self._apply_lora_to_model(
                        unet, lora_state_dict, self.current_lora_alpha, "lora_unet_"
                    )
                    if unet_lora_applied:
                        print("UNet LoRA applied successfully")
                    '''
                    # unet.load_lora_adapter(lora_state_dict, prefix=None)
                    unet = self.inject_lora_weights(unet=unet, lora_state_dict=lora_state_dict,
                                                    alpha=self.current_lora_alpha,
                                                    scale=None, inplace=True, verbose=True)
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

            if stop_flag and stop_flag():
                print("Generation interrupted")
                return None, {}

            print("Performing denoising loop...")
            # Denoising loop
            for i, t in enumerate(scheduler.timesteps):
                if stop_flag and stop_flag():
                    print("Generation interrupted")
                    self.clear_enhancements()
                    return None, {}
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
            step2_time = time.time() - step2_start
            print("Step 2: Complete.")

            if stop_flag and stop_flag():
                print("Generation interrupted")
                self.clear_enhancements()
                return None, {}

            # --- STEP 3: IMAGE DECODING (VAE) ---
            print("\nStep 3: Loading VAE...")
            step3_start = time.time()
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
            step3_time = time.time() - step3_start
            print("Step 3: Complete.")

            # Post-process image
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(0, 2, 3, 1).numpy()
            image = (image[0] * 255).round().astype("uint8")
            pil_image = Image.fromarray(image)

            if stop_flag and stop_flag():
                print("Generation interrupted")
                self.clear_enhancements()
                return None, {}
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
                'lora_applied': te_lora_applied or unet_lora_applied,
                'textual_inversion_applied': ti_loaded,
                'trigger_word': actual_trigger_word,
                'lora_path': self.current_lora_path,
                'textual_inversion_path': self.current_ti_path
            }
            if stop_flag and stop_flag():
                print("Generation interrupted")
                self.clear_enhancements()
                return None, {}

            print(f"\n--- Final Performance Report ---")
            print(f"Inference Time: {self.last_inference_time:.2f} seconds")
            print(f"   - Text Encoding (Load+Run): {step1_time:.2f}s")
            print(f"   - UNet Denoising (Load+Run): {step2_time:.2f}s")
            print(f"   - VAE Decoding (Load+Run): {step3_time:.2f}s")
            print(f"Peak VRAM Usage: {self.peak_vram_usage:.2f} MB")

            if self.current_lora_path:
                print(f"LoRA Status: {'Applied' if (te_lora_applied or unet_lora_applied) else 'Failed'}")
            if self.current_ti_path:
                print(f"Textual Inversion Status: {'Applied' if ti_loaded else 'Failed'}")
                if ti_loaded and actual_trigger_word:
                    print(f"  - Trigger word: '{actual_trigger_word}'")

            self.clear_enhancements()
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
