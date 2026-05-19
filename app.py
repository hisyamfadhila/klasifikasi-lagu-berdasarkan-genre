
import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import io


# KONFIGURASI
MODEL_PATH = "models/hasil.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ['blues', 'classical', 'country', 'disco', 'hiphop',
               'jazz', 'metal', 'pop', 'reggae', 'rock']

# LOAD MODEL
@st.cache_resource
def load_model():
    model = models.efficientnet_b2(weights=None)
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_features, len(CLASS_NAMES))
    
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    
    return model

# AUDIO TO SPECTROGRAM

def audio_to_spectrogram(audio_file):
    """Convert audio file to spectrogram image"""
    
    # Load audio
    y, sr = librosa.load(audio_file, duration=30, sr=22050)
    
    # Generate mel-spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128,
        n_fft=2048,
        hop_length=512,
        fmax=8000
    )
    
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 4))
    
    librosa.display.specshow(
        mel_spec_db,
        sr=sr,
        hop_length=512,
        x_axis=None,
        y_axis=None,
        cmap='viridis',
        ax=ax
    )
    
    ax.axis('off')
    fig.patch.set_visible(False)
    ax.patch.set_visible(False)
    plt.tight_layout(pad=0)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    # Save to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, facecolor='black')
    plt.close(fig)
    
    buf.seek(0)
    img = Image.open(buf).convert('RGB')
    
    return img

# TRANSFORM
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# STREAMLIT UI
st.set_page_config(page_title="Music Genre Classifier", page_icon="🎵")

st.title("🎵 Music Genre Classification")
st.write("Upload an audio file (.wav, .mp3) to predict its genre")

# Sidebar
st.sidebar.header("KELOMPOK 4")
st.sidebar.write(
    "1. Hisyam Fadhila Rahman")
st.sidebar.write(
    "2. Arif Efendi")
st.sidebar.write(
    "3. Muhammad Irfan Aprianto")
st.sidebar.write(
    "4. Rionaldi Nugroho")
st.sidebar.write(
    "5. Alfian Indra Jaya")


st.sidebar.header("genre")
for genre in CLASS_NAMES:
    st.sidebar.write(f"• {genre.capitalize()}")

# File uploader
uploaded_file = st.file_uploader("Choose an audio file", type=['wav', 'mp3'])

if uploaded_file is not None:
    # Display audio player
    st.audio(uploaded_file)
    
    with st.spinner("🔄 Processing audio..."):
        # Save temp file
        temp_path = "temp_audio.wav"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())
        
        try:
            # Convert to spectrogram
            spectrogram_img = audio_to_spectrogram(temp_path)
            
            # Display spectrogram
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Spectrogram")
                st.image(spectrogram_img, use_column_width=True)
            
            # Predict
            img_tensor = transform(spectrogram_img).unsqueeze(0).to(DEVICE)
            
            model = load_model()
            
            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
                _, predicted = torch.max(outputs, 1)
            
            predicted_genre = CLASS_NAMES[predicted.item()]
            confidence = probabilities[predicted.item()].item() * 100
            
            with col2:
                st.subheader("Prediction")
                st.success(f"**Genre: {predicted_genre.upper()}**")
                st.metric("Confidence", f"{confidence:.2f}%")
                
                # All probabilities
                st.write("**All Genre Probabilities:**")
                prob_dict = {CLASS_NAMES[i]: probabilities[i].item()*100 
                            for i in range(len(CLASS_NAMES))}
                
                # Sort by probability
                sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
                
                for genre, prob in sorted_probs:
                    st.progress(prob/100, text=f"{genre.capitalize()}: {prob:.2f}%")
        
        except Exception as e:
            st.error(f"Error processing audio: {e}")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center'>"
    "<p>UAS Kecerdasan Buatan | "
    "Kelompok 4</p>"
    "</div>",
    unsafe_allow_html=True
)