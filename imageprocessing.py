from PIL import Image, ImageOps
import handwriting
import numpy as np
import struct
import os

def q_image_to_pillow(q_img):
    width = q_img.width()
    height = q_img.height()
    ptr = q_img.bits()
    ptr.setsize(height * width * 4)
    arr = np.frombuffer(ptr, np.uint8).reshape((height, width, 4))
    return Image.fromarray(arr[:, :, :3], mode="RGB")

def process_with_pillow( q_img):
    pil_img = q_image_to_pillow(q_img)
    gray_img = pil_img.convert("L")
    gray_img = ImageOps.invert(gray_img)
    resized_img = gray_img.resize((28, 28), Image.Resampling.LANCZOS)
    resized_img.save("inverted_pillow.png", "PNG")
    img_a=np.array(resized_img)
    img_b=img_a/255.0
    return img_b.flatten().reshape(-1, 1)

        
if __name__ == "__main__":
    handwriting.init_app()
    process_with_pillow(handwriting.get_image())