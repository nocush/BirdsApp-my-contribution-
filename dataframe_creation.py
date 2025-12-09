import os
import numpy as np
import pandas as pd
import librosa
from glob import glob
import tensorflow as tf

df = pd.read_csv("dataset.csv")

print(f"Liczba gatunków przed filtrowaniem: {df['common_name'].nunique()}")
print(f"Liczba nagrań przed filtrowaniem: {df.shape[0]}")

# Filtering

MIN_RECORDINGS_PER_SPECIES = 30

filtered_rows = []
for index, row in df.iterrows():
    file_path = row['file_path']
    sound_type = row['sound_type']
    
    sound_type_dir = os.path.dirname(file_path)
    species_dir = os.path.dirname(sound_type_dir)
    subdirs = [d for d in os.listdir(species_dir) if os.path.isdir(os.path.join(species_dir, d))]
    
    if sound_type == 'call' and len(subdirs) > 1:
        continue
        
    filtered_rows.append(row)

filtered_df = pd.DataFrame(filtered_rows)
df = filtered_df

species_counts = df['species'].value_counts()
species_to_keep = species_counts[species_counts > MIN_RECORDINGS_PER_SPECIES].index
df = df[df['species'].isin(species_to_keep)]

print(f"Liczba gatunków po filtrze: {df['common_name'].nunique()}")
print(f"Liczba nagrań po filtrze: {df.shape[0]}")

# Process audio

def process_audio_segments(audio_file, segment_duration=10, sr=22050, target_width=430):
    y, _ = librosa.load(audio_file, sr=sr)
    print(f"Processing file: {audio_file}")
    
    samples_per_segment = sr * segment_duration
    total_segments = len(y) // samples_per_segment

    mel_specs = []
    
    for i in range(total_segments):
        start = i * samples_per_segment
        end = start + samples_per_segment
        y_segment = y[start:end]

        mel_spec = librosa.feature.melspectrogram(
            y=y_segment,
            sr=sr,
            n_fft=2048,
            hop_length=512,
            n_mels=128
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        current_width = mel_spec_db.shape[1]

        if current_width > target_width:
            mel_spec_db = mel_spec_db[:, :target_width]
        elif current_width < target_width:
            pad_width = target_width - current_width
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant', constant_values=-80)

        min_val = mel_spec_db.min()
        max_val = mel_spec_db.max()
        if max_val - min_val > 1e-6:
            mel_spec_normalized = (mel_spec_db - min_val) / (max_val - min_val)
        else:
            mel_spec_normalized = np.zeros_like(mel_spec_db)

        mel_specs.append(mel_spec_normalized)

    return mel_specs

# Build dataframe
data = []
for idx, row in df.iterrows():
    name = row["common_name"]
    filepath = row["file_path"]
    try:
        mel_specs = process_audio_segments(filepath)
        for spec in mel_specs:
            data.append({
                "name": name,
                "audiopath": filepath,
                "mel_spec": spec
            })
    except Exception as e:
        print(f"Error processing {filepath}: {e}")

df_train = pd.DataFrame(data)
df_train["class"] = df_train["name"].factorize()[0]

from sklearn.utils import shuffle
df_train = shuffle(df_train)

df_train.to_pickle('dataframe_386_classes.pkl')