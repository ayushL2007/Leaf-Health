import tensorflow as tf
from tensorflow.keras import layers, models
import os
import numpy as np

IMG_SIZE = (128, 128)
BATCH_SIZE = 32


def preprocess(image, label):
    image = tf.image.rgb_to_grayscale(image)
    edges = tf.image.sobel_edges(image)
    edges = tf.reduce_mean(edges, axis=-1)  # Collapse edge channels
                                            # Effectively making the dimensions (128,128,1) from (1,128,128,1)
    return edges, label

# Data augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
    layers.RandomZoom(height_factor=(-0.5, -0.5), width_factor=(-0.5, -0.5)),
    layers.RandomRotation(0.1)
])


def load_dataset(path):
    ds = tf.keras.preprocessing.image_dataset_from_directory(
        path,
        label_mode='binary',
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )
    ds = ds.map(lambda x, y: (data_augmentation(x), y))
    ds = ds.map(preprocess)
    return ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)

def build_model():
    model = models.Sequential([
        layers.Input(shape=(128,128,1)),
        layers.Conv2D(32, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


# Prediction function
def predict_likelihood(image_path: str):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img)

    img_array = tf.expand_dims(img_array, axis=0)  
    img_array = tf.image.rgb_to_grayscale(img_array)
    
    edges = tf.image.sobel_edges(img_array)
    edges = tf.reduce_mean(edges, axis=-1)
    

    score_healthy = model_healthy.predict(edges)[0][0]



    percent_blistered = score_healthy * 100

    return {
        "Healthy likelihood (%)": round(100-percent_blistered, 2),
        "Blistered likelihood (%)": round(percent_blistered, 2)
    }

if __name__ == "__main__":
    # Load datasets(for more info check funcs' comment)
    healthy_ds = load_dataset("C:\\Users\\ayush\\OneDrive\\Desktop\\data")

    # Train models
    model_healthy = build_model()

    model_healthy.fit(healthy_ds, epochs=10)

    print("ENTER E OR CTRL+C/Z TO EXIT")
    # while (True):
    #     test_image_path = input("Enter Image Path : ")
    #     if(test_image_path=="E"):
    #         exit()
    #     print("\n", predict_likelihood(test_image_path))

    for i in range(1,11):
        path = "C:\\Users\\ayush\\Downloads\\Test_leafs 00\\Test_leaf 0"
        path += str(i) + ".jpg"
        print(path)
        probablity = predict_likelihood(path)
        print(probablity)

