import torch
import numpy as np
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image

processor = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Large-hf")
model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Large-hf")

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(import urllib.request as request; request.urlopen(url)) # pseudo-code
