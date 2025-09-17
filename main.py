#!/usr/bin/env python3
import torch
import trimesh
from shap_e.diffusion.sample import sample_latents
from shap_e.models.download import load_model, load_config
from shap_e.diffusion.gaussian_diffusion import diffusion_from_config
from shap_e.util.notebooks import decode_latent_mesh
import random
import string

def generate_random_string(length):
    characters = string.ascii_letters + string.digits
    random_string = ''.join(random.choices(characters, k=length))
    return random_string

def generate_3d_model(prompt, output_file="output.obj"):
    DIRECTORY = "output/"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load models
    print("Loading models...")
    xm = load_model('transmitter', device=device)
    model = load_model('text300M', device=device)
    diffusion = diffusion_from_config(load_config('diffusion'))

    print(f"Generating: {prompt}")

    # Generate latents
    latents = sample_latents(
        batch_size=1,             # keep 1 for stability
        model=model,
        diffusion=diffusion,
        guidance_scale=12.0,      # natural but faithful to prompt
        model_kwargs=dict(texts=[prompt]),
        device=device,
        progress=True,
        clip_denoised=True,
        use_fp16=True,            # important on 4060
        use_karras=True,
        karras_steps=128,         # bump steps for smoother geometry
        sigma_min=1e-3,
        sigma_max=160,
        s_churn=0,
    )

    # Decode to mesh
    print("Decoding to mesh...")
    with torch.no_grad():
        tri_mesh = decode_latent_mesh(xm, latents[0]).tri_mesh()

    # Convert to trimesh (verts and faces are already numpy arrays)
    vertices = tri_mesh.verts
    faces = tri_mesh.faces
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

    # Save
    
    mesh.export(f"{DIRECTORY}{output_file}")
    print(f"Saved to {DIRECTORY}{output_file}")
    print(f"Vertices: {len(mesh.vertices)}, Faces: {len(mesh.faces)}")


if __name__ == "__main__":
    EXTENSION = ".obj"
    AUTOGEN_NAME = generate_random_string(10)
    FILENAME = f"{AUTOGEN_NAME}{EXTENSION}"
    INSTRUCTION = "Please input your prompt for the 3D Model: "
    prompt = input(INSTRUCTION)
    generate_3d_model(prompt, FILENAME)