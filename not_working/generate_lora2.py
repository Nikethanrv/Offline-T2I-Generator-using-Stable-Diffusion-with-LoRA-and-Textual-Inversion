from diffusers import StableDiffusionPipeline
import torch

# Define the model path and device
model_path = "../lora/arcane_offset.safetensors"
device = "cuda"

# Load the base Stable Diffusion pipeline
pipe = StableDiffusionPipeline.from_pretrained(
    "sd-legacy/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    use_safetensors=True,
    safety_checker=None
)

# Load the LoRA weights using the recommended method
# pipe.load_lora_weights(model_path)

# Move the pipeline to the specified device
pipe.to(device)

# Generate and save the image
prompt = "A pokemon with blue eyes."
image = pipe(prompt, num_inference_steps=50, guidance_scale=7.5).images[0]
image.save("pokemon.png")

'''
black image
'''