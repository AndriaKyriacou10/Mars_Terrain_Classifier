import gradio as gr
import numpy as np
import cv2
import torch
import segmentation_models_pytorch as smp
import os
# ------------------------------------------------------------------------- #
params = smp.encoders.get_preprocessing_params("resnet50", "imagenet")
mean = np.array(params['mean'], dtype=np.float32)
std = np.array(params['std'], dtype=np.float32)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, classes=4)
model.load_state_dict(torch.load('best_model.pt', weights_only=True, map_location=device))
model.to(device)
model.eval()

COLORS = np.array([[160, 82, 45], [0, 0, 255], [255, 215, 0], [255, 0, 0]], dtype=np.uint8)
CLASSES = ["soil", "bedrock", "sand", "big rock"]
examples = [os.path.join("demo_examples", f) for f in sorted(os.listdir("demo_examples"))]

def swatch(rgb, name):
    r, g, b = rgb
    return (f'<span style="display:inline-block;width:14px;height:14px;'
            f'background:rgb({r},{g},{b});border:1px solid #555;'
            f'vertical-align:middle;margin-right:4px;"></span>{name}')

legend = " &nbsp;&nbsp; ".join(swatch(c, n) for c, n in zip(COLORS, CLASSES))

description = (
    f"Labels: {legend}<br><br>"
    "Upload a Mars rover Navcam image. The sky and the rover's own body "
    "were excluded from training, so predictions there are not meaningful."
)

def convert_image(image):
    size = (512, 512)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) # ensure grayscale
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) # 3 channels
    image_resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    norm_img = ((image_resized/255.0) - mean)/std
    image_model = torch.tensor(norm_img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    return image_model, image_resized

@torch.no_grad()
def predict(image):  # image arrives as a NumPy array, (H, W, 3), uint8, RGB
    image_model, image_resized = convert_image(image)
    image_model = image_model.to(device)
    pred_labels = model(image_model).squeeze(dim=0).argmax(dim=0) # (H, W)
    pred_labels = pred_labels.cpu().numpy()
    color_mask = COLORS[pred_labels] # (H, W, 3)
    pred_image = cv2.addWeighted(image_resized, 0.6, color_mask, 0.4, 0)
    return pred_image       

demo = gr.Interface(
    flagging_mode="never",
    fn=predict,
    inputs=gr.Image(type="numpy", image_mode='RGB', label="Upload a rover image"),
    outputs=gr.Image(label="Result"),
    title="Mars Terrain Segmentation",
    description=description,
    examples=examples
)

if __name__ == '__main__':  
    demo.launch()               