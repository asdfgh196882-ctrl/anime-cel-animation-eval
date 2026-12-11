"""Download the models the evaluation uses, only from the original publishers:
- facebook/dinov2-base (Meta, Hugging Face, safetensors)
- openai/clip-vit-base-patch16 (OpenAI, Hugging Face, safetensors)
- DWPose-family whole-body pose + YOLOX person detector via rtmlib (weights served from download.openmmlab.com)
- lbpcascade_animeface.xml (nagadomi, plain OpenCV cascade XML, no executable code)
"""
import os, urllib.request
os.environ.setdefault('HF_HOME', r'D:\thesis_work\hf')
from transformers import AutoModel, AutoImageProcessor, CLIPModel, CLIPProcessor

for name in ['facebook/dinov2-base']:
    AutoImageProcessor.from_pretrained(name); AutoModel.from_pretrained(name, use_safetensors=True)
    print('ok', name)

cascade = r'D:\thesis_work\models\lbpcascade_animeface.xml'
os.makedirs(os.path.dirname(cascade), exist_ok=True)
if not os.path.exists(cascade):
    urllib.request.urlretrieve('https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/lbpcascade_animeface.xml', cascade)
import cv2
assert not cv2.CascadeClassifier(cascade).empty()
print('ok cascade')

from rtmlib import Wholebody
wb = Wholebody(mode='performance', backend='onnxruntime', device='cuda')
print('ok rtmlib wholebody')
