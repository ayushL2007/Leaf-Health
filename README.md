Thanks for sharing the updated version! Here's a concise breakdown of what this code does, tailored to your style and goals:

---

## 🧠 Purpose
This script trains a **binary image classifier** using TensorFlow to distinguish between **healthy** and **blistered** images—likely for plant pathology or dermatology. It uses **grayscale edge maps** as input features and applies **data augmentation** to improve generalization.

---

## Functions and their uses

### 1. **Preprocessing**
 
def preprocess(image, label)
  
- Converts RGB to grayscale this avoids extra weight on green colour of leave.
- Applies Sobel edge detection.
- Reduces edge channels to shape `(128, 128, 1)`.

### 2. **Data Augmentation**
 
data_augmentation = tf.keras.Sequential([...])
  
Applies:
- Random contrast and brightness
- Zoom-out (fixed factor)
- Small rotations

### 3. **Dataset Loader**
 
def load_dataset(path)
  
- Loads images from a directory with binary labels.
- Applies augmentation and preprocessing.
- Uses caching, shuffling, and prefetching for performance.

### 4. **Model Architecture**
 
def build_model()
- [Click Here](https://www.sciencedirect.com/science/article/pii/S2590123024020279#:~:text=Leaf%20disease%20detection%20plays%20a,and%20SVM%20for%20hyperspectral%20images.) for more info
#### A simple CNN:
- Input: `(128, 128, 1)` edge maps
- Layers: Conv2D → MaxPooling → Conv2D → MaxPooling → Flatten → Dense → Output
- Output: Sigmoid for binary classification

### 5. **Prediction Function**
 
def predict_likelihood(image_path)
  
- The model detects blisters on the basis of contrast and texture.
- Loads and preprocesses a single image.
- Predicts the likelihood of being **blistered**.
- Returns a dictionary with both healthy and blistered percentages.

### 6. **Main Execution**
 
if __name__ == "__main__"
  
- Loads training data from `\data` (Windows-style path).
- Builds and trains the model for 10 epochs.
- Enters a loop where users input image paths to get predictions.
- Typing `"E"` exits the loop.
