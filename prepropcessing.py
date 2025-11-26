import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =====================================================
# CONFIGURATION
# =====================================================
BASE_DIR = "ISL_CSLRT_Corpus"
SENTENCE_DIR = os.path.join(BASE_DIR, "Frames_Sentence_Level")
WORD_DIR = os.path.join(BASE_DIR, "Frames_Word_Level")
IMG_SIZE = (128, 128)
MAX_SEQ_LEN_SENT = 40
MAX_SEQ_LEN_WORD = 10
TEST_SPLIT = 0.2
AUGMENT_WORD_CLASSES = True  # Enable augmentation for underrepresented classes

# =====================================================
# IMAGE AUGMENTATION SETUP
# =====================================================
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

# =====================================================
# HELPER FUNCTIONS
# =====================================================
def load_frames_from_dir(folder_path, img_size=IMG_SIZE, augment=False):
    frames = []
    img_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')])
    for img_file in img_files:
        img_path = os.path.join(folder_path, img_file)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, img_size)
            frames.append(img)
    frames = np.array(frames)
    if augment and frames.shape[0] > 0:
        augmented_frames = []
        for frame in frames:
            frame = frame.reshape((1, *frame.shape))
            for _ in range(2):  # generate 2 augmented versions per frame
                aug_iter = datagen.flow(frame, batch_size=1)
                aug_frame = next(aug_iter)[0].astype(np.uint8)
                augmented_frames.append(aug_frame)
        frames = np.concatenate([frames, np.array(augmented_frames)], axis=0)
    return frames


def load_sentence_level_data():
    data, labels = [], []
    folders = [d for d in os.listdir(SENTENCE_DIR) if os.path.isdir(os.path.join(SENTENCE_DIR, d))]
    print(f"\n📂 Loading Sentence-Level Data ({len(folders)} folders)...")
    for folder in folders:
        path = os.path.join(SENTENCE_DIR, folder)
        signers = [sf for sf in os.listdir(path) if os.path.isdir(os.path.join(path, sf))]
        for signer in signers:
            signer_path = os.path.join(path, signer)
            frames = load_frames_from_dir(signer_path)
            if len(frames) > 0:
                data.append(frames)
                labels.append(folder)
    print(f"✅ Loaded {len(data)} sentence samples.")
    return data, labels

def load_word_level_data():
    data, labels = [], []
    folders = [d for d in os.listdir(WORD_DIR) if os.path.isdir(os.path.join(WORD_DIR, d))]
    print(f"\n📂 Loading Word-Level Data ({len(folders)} folders)...")
    for folder in folders:
        path = os.path.join(WORD_DIR, folder)
        # Check if augmentation should be applied
        augment = AUGMENT_WORD_CLASSES
        frames = load_frames_from_dir(path, augment=augment)
        if len(frames) > 0:
            data.append(frames)
            labels.append(folder)
    print(f"✅ Loaded {len(data)} word samples.")
    return data, labels

# =====================================================
# LOAD DATA
# =====================================================
sentence_data, sentence_labels = load_sentence_level_data()
word_data, word_labels = load_word_level_data()

# =====================================================
# LABEL ENCODING
# =====================================================
sentence_encoder = LabelEncoder()
word_encoder = LabelEncoder()

y_sentence = sentence_encoder.fit_transform(sentence_labels)
y_word = word_encoder.fit_transform(word_labels)

np.save("label_classes_sentence.npy", sentence_encoder.classes_)
np.save("label_classes_word.npy", word_encoder.classes_)

# =====================================================
# PAD SEQUENCES
# =====================================================
print("\n📏 Padding sequences...")
X_sentence = pad_sequences(sentence_data, maxlen=MAX_SEQ_LEN_SENT, dtype='float32', padding='post', truncating='post')
X_word = pad_sequences(word_data, maxlen=MAX_SEQ_LEN_WORD, dtype='float32', padding='post', truncating='post')

# Normalize
X_sentence = X_sentence / 255.0
X_word = X_word / 255.0

# =====================================================
# SAFE TRAIN/TEST SPLIT
# =====================================================
print("\n✂️ Splitting train/test data...")

def safe_train_test_split(X, y, test_size, random_state=42):
    try:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    except ValueError:
        print("⚠️ Warning: Some classes have <2 samples. Using unstratified split.")
        return train_test_split(X, y, test_size=test_size, random_state=random_state)

X_train_sent, X_test_sent, y_train_sent, y_test_sent = safe_train_test_split(X_sentence, y_sentence, TEST_SPLIT)
X_train_word, X_test_word, y_train_word, y_test_word = safe_train_test_split(X_word, y_word, TEST_SPLIT)

# =====================================================
# SAVE DATASETS
# =====================================================
os.makedirs("preprocessed_data", exist_ok=True)
np.save("preprocessed_data/X_train_sentence.npy", X_train_sent)
np.save("preprocessed_data/X_test_sentence.npy", X_test_sent)
np.save("preprocessed_data/y_train_sentence.npy", y_train_sent)
np.save("preprocessed_data/y_test_sentence.npy", y_test_sent)
np.save("preprocessed_data/X_train_word.npy", X_train_word)
np.save("preprocessed_data/X_test_word.npy", X_test_word)
np.save("preprocessed_data/y_train_word.npy", y_train_word)
np.save("preprocessed_data/y_test_word.npy", y_test_word)

# =====================================================
# SUMMARY
# =====================================================
print("\n✅ Preprocessing with augmentation completed!")
print(f"Sentence-level samples: {len(sentence_data)} | Classes: {len(sentence_encoder.classes_)}")
print(f"Word-level samples: {len(word_data)} | Classes: {len(word_encoder.classes_)}")
print(f"Train/Test Split: {100*(1-TEST_SPLIT)}% / {100*TEST_SPLIT}%")
print("Saved preprocessed data in 'preprocessed_data/' folder.")
