import os
import random
from PIL import Image
def generate_negative_patches(image_path, output_dir, num_patches=50, patch_size=64):
    os.makedirs(output_dir, exist_ok=True)
    img = Image.open(image_path).convert("RGB")
    W, H = img.size

    for i in range(num_patches):
        x = random.randint(0, W - patch_size)
        y = random.randint(0, H - patch_size)
        patch = img.crop((x, y, x + patch_size, y + patch_size))
        patch.save(os.path.join(output_dir, f"bg_big_c_92_{i:03d}.png"))



if __name__ == "__main__":
    image_path = "background_big.png"
    output_dir = "C:\\Users\omar_\Documents\github\crossword_game_analysis\single_letters\\background"
    generate_negative_patches(image_path, output_dir, num_patches=200, patch_size=64)


