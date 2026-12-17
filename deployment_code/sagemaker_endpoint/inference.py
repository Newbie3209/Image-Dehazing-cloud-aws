import io, torch, numpy as np
from PIL import Image
from lightdehazeNet import LightDehaze_Net

def model_fn(model_dir):
    model = LightDehaze_Net()
    state = torch.load(f"{model_dir}/model.pth", map_location="cpu")
    if isinstance(state, dict):
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state)
    else:
        model = state
    model.eval()
    return model

def input_fn(body, content_type):
    img = Image.open(io.BytesIO(body)).convert("RGB")
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    return x.permute(2, 0, 1).unsqueeze(0)

def predict_fn(x, model):
    with torch.no_grad():
        return model(x).clamp(0, 1)

def output_fn(y, accept):
    arr = (y.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()
