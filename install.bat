from shap_e.models.renderer import decode_latent_mesh

print("Decoding to mesh...")
with torch.no_grad():
    mesh = decode_latent_mesh(xm, latents[0]).tri_mesh()

# Save directly
mesh.export(output_file)
print(f"Saved to {output_file}")
print(f"Vertices: {len(mesh.vertices)}, Faces: {len(mesh.faces)}")
