import streamlit
import optuna
import shutil
import gdown
import os
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, GlobalAveragePooling2D, Flatten, Dense, Dropout, Input, Add, BatchNormalization, Activation
)
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from optuna.integration import TFKerasPruningCallback

# Dataset Preprocessing
def preprocess_data(dataset_dir, target_size=(128, 128), batch_size=32):
    datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)

    train_data = datagen.flow_from_directory(
        os.path.join(dataset_dir, 'training'),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True,
    )

    val_data = datagen.flow_from_directory(
        os.path.join(dataset_dir, 'testing'),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
    )

    return train_data, val_data

# Custom CNN Block (Multiple Convolution + Pooling)
def custom_cnn_block(input_tensor, trial, block_idx):
    num_conv_layers = trial.suggest_int(f"block_{block_idx}_num_conv", 1, 3)
    filters = trial.suggest_categorical(f"block_{block_idx}_filters", [32, 64, 128])
    kernel_size = trial.suggest_categorical(f"block_{block_idx}_kernel_size", [(3, 3), (5, 5)])
    use_batchnorm = trial.suggest_categorical(f"block_{block_idx}_use_batchnorm", [True, False])
    use_residual = trial.suggest_categorical(f"block_{block_idx}_use_residual", [True, False])

    x = input_tensor
    for _ in range(num_conv_layers):
        x = Conv2D(filters, kernel_size, padding="same", activation="relu")(x)
        if use_batchnorm:
            x = BatchNormalization()(x)

    if use_residual:
        residual = Conv2D(filters, (1, 1), padding="same")(input_tensor)
        x = Add()([x, residual])

    x = MaxPooling2D(pool_size=(2, 2))(x)
    return x

# Dynamic Custom CNN Model Builder
def create_model(trial, input_shape, num_classes):
    inputs = Input(shape=input_shape)
    x = inputs

    # Suggest number of CNN blocks
    num_blocks = trial.suggest_int("num_blocks", 2, 6)

    # Add custom CNN blocks
    for block_idx in range(num_blocks):
        x = custom_cnn_block(x, trial, block_idx)

    # Global pooling instead of Flatten (to generalize for large datasets)
    x = GlobalAveragePooling2D()(x)

    # Fully connected layers
    num_dense_layers = trial.suggest_int("num_dense_layers", 1, 3)
    dense_units = trial.suggest_categorical("dense_units", [64, 128, 256])
    dropout_rate = trial.suggest_float("dropout_rate", 0.2, 0.5)
    for _ in range(num_dense_layers):
        x = Dense(dense_units, activation="relu")(x)
        x = Dropout(dropout_rate)(x)

    # Output layer
    outputs = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs, outputs)

    # Compile the model
    optimizer_name = trial.suggest_categorical("optimizer", ["adam", "sgd"])
    learning_rate = trial.suggest_loguniform("learning_rate", 1e-4, 1e-2)
    optimizer = Adam(learning_rate=learning_rate) if optimizer_name == "adam" else SGD(learning_rate=learning_rate)

    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])

    print(model.summary())
    return model

# Objective Function for Optuna
def objective(trial):

    os.makedirs('temp_data', exist_ok=True)  # Temporary folder for data
    data_zip_path = 'temp_data/data.zip'
    os.system(f"gdown --id {drive_link.split('/')[-2]} -O {data_zip_path}")

    shutil.unpack_archive(data_zip_path, 'temp_data/')

    dataset_dir = "./temp_data/data"  # Dataset directory
    target_size = (128, 128)  # Image size
    batch_size = 32

    # Preprocess data
    train_data, val_data = preprocess_data(dataset_dir, target_size, batch_size)

    # Get input shape and number of classes
    input_shape = train_data.image_shape
    num_classes = len(train_data.class_indices)

    # Build custom CNN model
    model = create_model(trial, input_shape, num_classes)

    # Train the model
    with tf.device("/GPU:0"):  # Use GPU if available
        history = model.fit(
            train_data,
            epochs=10,
            validation_data=val_data,
            callbacks=[TFKerasPruningCallback(trial, "val_accuracy")],
            verbose=1,
        )

    # Evaluate the model
    val_loss, val_accuracy = model.evaluate(val_data, verbose=0)
    return val_accuracy

# Run Optuna Study
def run_study():
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=5)  # Number of trials

    st.write("Best trial:")
    trial = study.best_trial
    st.write(f"  Accuracy: {trial.value}")
    st.write("  Best hyperparameters: ", trial.params)

    st.write(save_best_model(study, "/temp_data/data", (128, 128), 32))

    return study

# Save the best model and export its code
def save_best_model(study, dataset_dir, target_size, batch_size):
    trial = study.best_trial
    print(f"Best Accuracy: {trial.value}")
    print(f"Best Hyperparameters: {trial.params}")

    # Preprocess data to get input shape and num_classes
    train_data, val_data = preprocess_data(dataset_dir, target_size, batch_size)
    input_shape = train_data.image_shape
    num_classes = len(train_data.class_indices)

    # Rebuild the best model using the best hyperparameters
    best_model = create_model(optuna.trial.FixedTrial(trial.params), input_shape, num_classes)

    # Save the model as an .h5 file
    model_path = "models/best_model.h5"
    best_model.save(model_path)
    print(f"Best model saved to {model_path}")

    # Generate the best model's code as a Python script
    model_code = f"""
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, GlobalAveragePooling2D, Flatten, Dense, Dropout, Input, Add, BatchNormalization, Activation
)

def create_best_model(input_shape, num_classes):
    inputs = Input(shape={input_shape})
    x = inputs
"""
    # Reconstruct the CNN blocks from the hyperparameters
    num_blocks = trial.params["num_blocks"]
    for block_idx in range(num_blocks):
        num_conv_layers = trial.params[f"block_{block_idx}_num_conv"]
        filters = trial.params[f"block_{block_idx}_filters"]
        kernel_size = trial.params[f"block_{block_idx}_kernel_size"]
        use_batchnorm = trial.params[f"block_{block_idx}_use_batchnorm"]
        use_residual = trial.params[f"block_{block_idx}_use_residual"]

        model_code += f"""
    # Block {block_idx}
    for _ in range({num_conv_layers}):
        x = Conv2D({filters}, {kernel_size}, padding="same", activation="relu")(x)
        {'x = BatchNormalization()(x)' if use_batchnorm else ''}
    {'x = Add()([x, Conv2D({filters}, (1, 1), padding="same")(inputs)])' if use_residual else ''}
    x = MaxPooling2D(pool_size=(2, 2))(x)
"""

    # Add the global pooling and dense layers
    num_dense_layers = trial.params["num_dense_layers"]
    dense_units = trial.params["dense_units"]
    dropout_rate = trial.params["dropout_rate"]
    model_code += f"""
    x = GlobalAveragePooling2D()(x)
    for _ in range({num_dense_layers}):
        x = Dense({dense_units}, activation="relu")(x)
        x = Dropout({dropout_rate})(x)
    outputs = Dense({num_classes}, activation="softmax")(x)
    model = Model(inputs, outputs)
    return model
"""
    # Save the model's code to a file
    
    return model_code


import streamlit as st
import re
import os
from pathlib import Path

# Set Streamlit Page Config
st.set_page_config(page_title="AI Model Trainer", layout="wide")

# Apply Custom CSS for Terminal-like UI
st.markdown("""
    <style>
    body {
        background-color: black;
        color: lime;
        font-family: 'Courier New', monospace;
    }
    input, textarea, select {
        background-color: black !important;
        color: lime !important;
        border: 1px solid lime !important;
    }
    .stButton>button {
        background-color: black;
        color: lime;
        border: 1px solid lime;
    }
    </style>
""", unsafe_allow_html=True)

# App Header
st.title("💾 Deep Learning Optimization")

# Description of Folder Structure
st.markdown("""
### Upload Instructions 📂
Please provide a **Google Drive Zip file link**. The folder should be structured as follows:

- **Data.zip/Data**  
  - **Training/** (Contains subfolders for each class with images)  
  - **Testing/** (Contains subfolders for each class with images)  

Example:

```
Data.zip/Data/
│-- Training/
│   │-- ClassA/
│   │   │-- image1.jpg
│   │   │-- image2.jpg
│   │-- ClassB/
│       │-- image3.jpg
│       │-- image4.jpg
│-- Testing/
    │-- ClassA/
    │-- ClassB/
```

📌 *Ensure that the Google Drive link is a direct file link.*
""")

# User Input: Google Drive Link
drive_link = st.text_input("🔗 Enter Google Drive File Link:")

# Function to Validate Google Drive Link
def validate_drive_link(link):
    pattern = r"https:\/\/drive\.google\.com\/file\/d\/([a-zA-Z0-9_-]+)"
    match = re.search(pattern, link)
    return match.group(1) if match else None

if drive_link:
    file_id = validate_drive_link(drive_link)
    if file_id:
        st.success("✅ Valid Google Drive Link!")
        # Simulating model training process
        st.write("🚀 Processing and training your model...")
        
        st.write(run_study())

        shutil.rmtree('temp_data')
        print("Temporary data cleared.")
        
        # Provide Download Option
        with open("models/best_model.h5", "rb") as file:
            st.download_button(label="📥 Download Trained Model (.h5)", data=file, file_name="trained_model.h5")
    else:
        st.error("❌ Invalid Google Drive File Link. Please check the format.")



# # Main Execution
# if __name__ == "__main__":
#     study = run_study()

