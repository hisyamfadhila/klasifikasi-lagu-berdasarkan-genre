

import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# KONFIGURASI PARAMETER

# Path folders
AUDIO_DIR = "D:\download fdm\genre lagu\Data\genres_original\jazz"      # Folder audio input
OUTPUT_DIR = "D:\download fdm\genre lagu\Data\Jazz"        # Folder output spectrogram

# Parameter audio processing
SAMPLE_RATE = 22050      # Sampling rate (Hz)
DURATION = 30            # Durasi audio yang diambil (detik)
N_MELS = 128            # Jumlah mel bins
N_FFT = 2048            # FFT window size
HOP_LENGTH = 512        # Hop length (samples)
FMAX = 8000             # Maximum frequency (Hz)

# Parameter gambar
FIG_SIZE = (10, 4)      # Ukuran figure (inch)
DPI = 100               # Resolution
COLORMAP = 'viridis'    # Color scheme (viridis, magma, inferno)

# FUNGSI 1: LOAD DAN PROCESS AUDIO

def load_audio(file_path, sr=SAMPLE_RATE, duration=DURATION):
    """
    Load file audio dan ambil durasi tertentu
    
    Args:
        file_path (str): Path ke file audio
        sr (int): Sample rate
        duration (int): Durasi audio (detik)
        
    Returns:
        y (np.array): Audio time series
        sr (int): Sample rate
    """
    try:
        # Load audio dengan librosa
        y, sr = librosa.load(file_path, sr=sr, duration=duration)
        
        # Pad jika durasi kurang dari 30 detik
        if len(y) < sr * duration:
            pad_length = sr * duration - len(y)
            y = np.pad(y, (0, pad_length), mode='constant')
            
        return y, sr
    
    except Exception as e:
        print(f"❌ Error loading {file_path}: {e}")
        return None, None

# FUNGSI 2: GENERATE MEL-SPECTROGRAM

def generate_mel_spectrogram(y, sr, 
                            n_mels=N_MELS, 
                            n_fft=N_FFT, 
                            hop_length=HOP_LENGTH,
                            fmax=FMAX):
    """
    Generate mel-spectrogram dari audio time series
    
    Args:
        y (np.array): Audio time series
        sr (int): Sample rate
        n_mels (int): Number of mel bands
        n_fft (int): FFT window size
        hop_length (int): Hop length
        fmax (int): Maximum frequency
        
    Returns:
        mel_spec_db (np.array): Mel-spectrogram dalam dB scale
    """
    # Hitung mel-spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmax=fmax
    )
    
    # Konversi ke dB scale (logarithmic)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    return mel_spec_db

# FUNGSI 3: SAVE SPECTROGRAM AS IMAGE

def save_spectrogram_image(mel_spec_db, output_path, 
                          sr=SAMPLE_RATE,
                          hop_length=HOP_LENGTH,
                          figsize=FIG_SIZE,
                          dpi=DPI,
                          cmap=COLORMAP):
    """
    Save mel-spectrogram sebagai gambar (tanpa axis/border)
    
    Args:
        mel_spec_db (np.array): Mel-spectrogram data
        output_path (str): Path output gambar
        sr (int): Sample rate
        hop_length (int): Hop length
        figsize (tuple): Figure size
        dpi (int): Resolution
        cmap (str): Colormap
    """
    # Create figure dan axis
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Plot spectrogram (TANPA axis labels)
    librosa.display.specshow(
        mel_spec_db,
        sr=sr,
        hop_length=hop_length,
        x_axis=None,        # Hapus x-axis
        y_axis=None,        # Hapus y-axis
        cmap=cmap,
        ax=ax
    )
    
    # CRITICAL: Remove semua border/axis/padding
    ax.axis('off')                          # Matikan axis
    fig.patch.set_visible(False)            # Hapus figure background
    ax.patch.set_visible(False)             # Hapus axis background
    plt.tight_layout(pad=0)                 # No padding
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # Full canvas
    
    # Save gambar dengan background hitam
    plt.savefig(
        output_path,
        format='png',
        bbox_inches='tight',
        pad_inches=0,
        facecolor='black',      # Background hitam (seperti GTZAN)
        edgecolor='none'
    )
    
    plt.close(fig)  # Tutup figure untuk free memory

# FUNGSI 4: BATCH PROCESSING

def convert_dataset(audio_dir, output_dir):
    """
    Convert semua audio dalam dataset ke spectrogram
    
    Args:
        audio_dir (str): Folder audio input
        output_dir (str): Folder output spectrogram
    """
    # Get list genre folders
    genres = [d for d in os.listdir(audio_dir) 
              if os.path.isdir(os.path.join(audio_dir, d))]
    
    print(f"🎵 Found {len(genres)} genres: {genres}\n")
    
    total_converted = 0
    total_failed = 0
    
    # Loop setiap genre
    for genre in genres:
        print(f"📁 Processing genre: {genre}")
        
        # Create output folder
        genre_audio_path = os.path.join(audio_dir, genre)
        genre_output_path = os.path.join(output_dir, genre)
        os.makedirs(genre_output_path, exist_ok=True)
        
        # Get audio files
        audio_files = [f for f in os.listdir(genre_audio_path) 
                      if f.endswith(('.wav', '.mp3', '.au'))]
        
        # Progress bar
        for audio_file in tqdm(audio_files, desc=f"{genre:12s}"):
            audio_path = os.path.join(genre_audio_path, audio_file)
            
            # Output filename (ganti extension ke .png)
            output_filename = os.path.splitext(audio_file)[0] + '.png'
            output_path = os.path.join(genre_output_path, output_filename)
            
            # Skip jika sudah ada
            if os.path.exists(output_path):
                continue
            
            try:
                # 1. Load audio
                y, sr = load_audio(audio_path)
                
                if y is None:
                    total_failed += 1
                    continue
                
                # 2. Generate mel-spectrogram
                mel_spec_db = generate_mel_spectrogram(y, sr)
                
                # 3. Save as image
                save_spectrogram_image(mel_spec_db, output_path)
                
                total_converted += 1
                
            except Exception as e:
                print(f"\n❌ Error processing {audio_file}: {e}")
                total_failed += 1
        
        print(f"✅ {genre}: Converted {len(audio_files)} files\n")
    
    # Summary
    print("="*60)
    print(f"🎉 CONVERSION COMPLETE!")
    print(f"✅ Successfully converted: {total_converted} files")
    print(f"❌ Failed: {total_failed} files")
    print(f"📁 Output location: {output_dir}")
    print("="*60)


# MAIN EXECUTION

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🎵 AUDIO TO SPECTROGRAM CONVERTER")
    print("   By: hisyamfadhila")
    print("   Date: 2025-11-19")
    print("="*60 + "\n")
    
    # Check input directory
    if not os.path.exists(AUDIO_DIR):
        print(f"❌ Error: Audio directory not found: {AUDIO_DIR}")
        print("Please create the directory and add audio files.")
        exit(1)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Run conversion
    convert_dataset(AUDIO_DIR, OUTPUT_DIR)
    
    print("\n✨ Ready for training! Run '2_train_model.py' next.\n")