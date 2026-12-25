import streamlit as st, torch, torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import numpy as np, cv2
from model import ChestCNN

st.set_page_config(page_title="Chest X-Ray AI", layout="wide")
st.title("🫁 Chest X-Ray - COVID & Pneumonia Detection")
st.write("Custom CNN from Scratch + CLAHE | Train/Val/Test | Test Acc: 87.48%")

@st.cache_resource
def load_model():
    m = ChestCNN(3)
    m.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
    m.eval(); return m
model = load_model()
classes = ['COVID-19', 'Normal', 'Pneumonia']

def apply_clahe(pil_img):
    img = np.array(pil_img.convert('L'))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return Image.fromarray(clahe.apply(img))

def preprocess(image):
    image = apply_clahe(image)
    tf = transforms.Compose([transforms.Resize((224,224)), transforms.Grayscale(1), transforms.ToTensor(), transforms.Normalize([0.5],[0.5])])
    return tf(image).unsqueeze(0)

def get_gradcam(model, input_tensor, target):
    grads=[]; acts=[]
    def save_grad(g): grads.append(g)
    def save_act(m,i,o): acts.append(o); o.register_hook(save_grad)
    h = model.block4.register_forward_hook(save_act)
    out = model(input_tensor); h.remove()
    model.zero_grad(); out[0,target].backward()
    g=grads[0][0]; a=acts[0][0]; w=g.mean(dim=(1,2))
    cam=torch.zeros(14,14)
    for i,wi in enumerate(w): cam+=wi*a[i]
    cam=F.relu(cam); cam=cam/cam.max()
    return cv2.resize(cam.detach().numpy(), (224,224))

page = st.sidebar.selectbox("الصفحة", ["🔍 التشخيص", "🔥 Grad-CAM", "ℹ️ عن الموديل"])
uploaded = st.file_uploader("ارفع أشعة صدر", type=['jpg','png','jpeg'])

if uploaded and page=="🔍 التشخيص":
    image = Image.open(uploaded).convert('L')
    col1, col2 = st.columns(2)
    col1.image(image, caption="الأصلية", use_container_width=True)
    inp = preprocess(image)
    with torch.no_grad():
        probs = F.softmax(model(inp), dim=1)[0]*100
    pred = torch.argmax(probs).item()
    col2.subheader(f"النتيجة: {classes[pred]}")
    for i,c in enumerate(classes):
        col2.progress(int(probs[i].item()), text=f"{c}: {probs[i].item():.1f}%")
    if classes[pred]=='Normal': col2.success("✅ سليمة")
    else: col2.error(f"⚠️ اشتباه {classes[pred]} - راجع الطبيب")

if uploaded and page=="🔥 Grad-CAM":
    image = Image.open(uploaded).convert('L')
    inp = preprocess(image); inp.requires_grad=True
    with torch.no_grad():
        probs = F.softmax(model(inp), dim=1)[0]*100
    pred = torch.argmax(probs).item()
    cam = get_gradcam(model, inp, pred)
    orig = np.array(image.resize((224,224)))
    orig_rgb = cv2.cvtColor(orig, cv2.COLOR_GRAY2RGB)
    heat = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(orig_rgb, 0.6, heat, 0.4, 0)
    c1,c2 = st.columns(2)
    c1.image(orig_rgb, caption="الأصلية", use_container_width=True)
    c2.image(overlay, caption=f"Heatmap - {classes[pred]}", use_container_width=True)
    st.write("الأحمر = المكان اللي الموديل ركز عليه. في COVID بيبقى منتشر، في Pneumonia بيبقى مركز في بقعة.")

if page=="ℹ️ عن الموديل":
    st.write("""
    - Architecture: Custom CNN 4 Blocks، من الصفر، مفيش Pretrained
    - Preprocessing: CLAHE (8x8) + Resize 224 + Normalize
    - Split: 70% Train / 15% Val / 15% Test
    - Dataset: COVID-19 Radiography Database
    - Test Accuracy: 87.48%
    - Augmentation: Flip + Rotation 10°
    """)