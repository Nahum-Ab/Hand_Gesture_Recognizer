import os
import numpy as np
import cv2
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping

# Set parameters
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32
EPOCHS = 50
DATASET_PATH = r'C://Users//acer//OneDrive//Desktop//Hand-Gesture-Recognizer//leapGestRecog'

def load_image(img_path):
    if not os.path.exists(img_path):  # Check if the file exists
        print(f"Warning: File {img_path} does not exist. Skipping.")
        return None
    try:
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Unable to load image {img_path}. Skipping.")
            return None
        img = cv2.resize(img, (IMG_HEIGHT, IMG_WIDTH))
        return img.astype(np.float32) / 255.0  # Normalize and convert to float32
    except Exception as e:
        print(f"Error loading image {img_path}: {e}")
        return None

def image_generator(data_dir, batch_size):
    class_names = os.listdir(data_dir)
    while True:  # Loop forever so the generator never terminates
        for label in class_names:
            class_dir = os.path.join(data_dir, label)
            if not os.path.isdir(class_dir):
                print(f"Warning: {class_dir} is not a directory. Skipping.")
                continue

            # Iterate through each subdirectory to find image files
            for subdir in os.listdir(class_dir):
                subdir_path = os.path.join(class_dir, subdir)
                if not os.path.isdir(subdir_path):
                    print(f"Warning: {subdir_path} is not a directory. Skipping.")
                    continue

                img_files = [os.path.join(subdir_path, img_file) for img_file in os.listdir(subdir_path) if img_file.lower().endswith(('.png', '.jpg', '.jpeg'))]
                batch_images = []
                batch_labels = []

                for img_file in img_files:
                    img = load_image(img_file)
                    if img is not None:
                        batch_images.append(img)
                        batch_labels.append(class_names.index(label))

                    if len(batch_images) == batch_size:
                        yield np.array(batch_images), to_categorical(np.array(batch_labels), num_classes=len(class_names))
                        batch_images, batch_labels = [], []  # Reset for the next batch

                # Yield any remaining images in the last batch
                if batch_images:
                    yield np.array(batch_images), to_categorical(np.array(batch_labels), num_classes=len(class_names))

# Create the model
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(len(os.listdir(DATASET_PATH)), activation='softmax'))  # Adjust based on class count

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Create the generator
train_gen = image_generator(DATASET_PATH, BATCH_SIZE)

# Train the model using the generator
steps_per_epoch = sum(len(os.listdir(os.path.join(DATASET_PATH, label))) for label in os.listdir(DATASET_PATH)) // BATCH_SIZE
history = model.fit(train_gen, steps_per_epoch=steps_per_epoch, epochs=EPOCHS)

# Real-time gesture recognition
cap = cv2.VideoCapture(0)  # Capture from webcam
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess the frame
    frame_resized = cv2.resize(frame, (IMG_HEIGHT, IMG_WIDTH))
    frame_normalized = frame_resized.astype(np.float32) / 255.0
    frame_reshaped = np.expand_dims(frame_normalized, axis=0)  # Add batch dimension

    # Predict gesture
    prediction = model.predict(frame_reshaped)
    predicted_class = os.listdir(DATASET_PATH)[np.argmax(prediction)]

    # Display the prediction
    cv2.putText(frame, f'Gesture: {predicted_class}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.imshow('Gesture Recognition', frame)

    # Exit keys for the program
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()