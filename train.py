import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import pickle

# ===== Cấu hình =====
data_dir = "dataset"
img_size = (64, 64)   # Giữ kích thước ảnh như ANN cũ
batch_size = 16
epochs = 50

model_path = "money_cnn.h5"
label_path = "label_encoder.pkl"
classes_path = "money_classes.txt"

# ===== LOAD DỮ LIỆU =====
X, y = [], []
class_names = sorted(os.listdir(data_dir))

for label in class_names:
    folder = os.path.join(data_dir, label)
    if not os.path.isdir(folder):
        continue
    for file in os.listdir(folder):
        if file.lower().endswith(('.jpg', '.png', '.jpeg')):
            try:
                img = load_img(os.path.join(folder, file),
                               target_size=img_size, color_mode="rgb")  # ảnh màu
                img = img_to_array(img) / 255.0
                X.append(img)
                y.append(label)
            except Exception as e:
                print("❌ Lỗi load ảnh:", file, e)

X = np.array(X)
y = np.array(y)

print("✅ Dữ liệu ảnh:", X.shape, " | Số lớp:", len(set(y)))

# ===== ENCODER =====
le = LabelEncoder()
y_encoded = le.fit_transform(y)

with open(label_path, "wb") as f:
    pickle.dump(le, f)

# ===== TRAIN-VAL SPLIT =====
X_train, X_val, y_train, y_val = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# ===== DATA AUGMENTATION =====
train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator()

train_gen = train_datagen.flow(X_train, y_train, batch_size=batch_size)
val_gen = val_datagen.flow(X_val, y_val, batch_size=batch_size)

# ===== XÂY DỰNG MODEL CNN =====
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(*img_size, 3)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation="relu"),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer=Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ===== CALLBACKS =====
early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
checkpoint = ModelCheckpoint(model_path, monitor="val_accuracy", save_best_only=True)

# ===== TRAIN =====
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# ===== SAVE CLASS NAMES =====
with open(classes_path, "w", encoding="utf-8") as f:
    for c in class_names:
        f.write(c + "\n")

print("✅ Model CNN đã lưu:", model_path)
