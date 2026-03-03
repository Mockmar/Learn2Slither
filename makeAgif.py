from PIL import Image
import glob

frames = [Image.open(f) for f in sorted(glob.glob("frames/frame_*.png"))]
frames[0].save("snake.gif",
               save_all=True,
               append_images=frames[1:],
               duration=100,
               loop=0)