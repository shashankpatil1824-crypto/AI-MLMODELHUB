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
import io
import builtins
import warnings
# For visualizations
from optuna.visualization import plot_optimization_history, plot_parallel_coordinate, plot_slice, plot_contour, plot_param_importances
warnings.filterwarnings("ignore")

# from tensorflow.keras import mixed_precision
# mixed_precision.set_global_policy('mixed_float16')


# Redirect print statements to Streamlit
def streamlit_print(*args, **kwargs):
    message = " ".join(map(str, args))  # Combine all arguments into a single string
    st.write(message)

builtins.print = streamlit_print  # Override the built-in print function

# Dataset Preprocessing
def preprocess_data(dataset_dir, target_size, batch_size):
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
    kernel_size = (3,3)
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
    # dropout_rate = 0.2
    for _ in range(num_dense_layers):
        x = Dense(dense_units, activation="relu")(x)

    # Output layer
    outputs = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs, outputs)


    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    return model


# Suppress warnings
warnings.filterwarnings("ignore")
best_accuracy = 0.0  # Start with a low value
best_model_path = "models/best_model.h5"

def objective(trial):
    global best_accuracy  # Track across trials

    dataset_dir = "./temp_data/data"  # Dataset directory
    target_size = (64,64)  # Image size
    batch_size = 32

    # Preprocess data
    train_data, val_data = preprocess_data(dataset_dir, target_size, batch_size)

    # Get input shape and number of classes
    input_shape = train_data.image_shape
    num_classes = len(train_data.class_indices)

    # Build custom CNN model
    model = create_model(trial, input_shape, num_classes)

    # Display the model summary in Streamlit
    with st.expander("Model Summary", expanded=True):
        summary_io = io.StringIO()
        model.summary(print_fn=lambda x: summary_io.write(x + "\n"))
        st.text(summary_io.getvalue())

    # Placeholder for logs
    logs_placeholder = st.empty()  # Streamlit placeholder

    # Custom Callback for Streamlit Logs
    class StreamlitCallback(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.logs_table = []  # Store logs for each epoch as a table

        def on_epoch_end(self, epoch, logs=None):
            # Store logs as a dictionary for the current epoch
            epoch_logs = {"Epoch": epoch + 1}
            epoch_logs.update({key: round(value, 4) for key, value in logs.items()})
            self.logs_table.append(epoch_logs)

            # Display logs in a table format without the extra index column
            with logs_placeholder.container():
                st.markdown("### Training Logs")
                st.dataframe(self.logs_table, use_container_width=True)  # Use DataFrame for a clean table format

    # Train the model
    epochs = 10  # Number of epochs
  # Use GPU if available
    history = model.fit(
        train_data,
        epochs=epochs,
        validation_data=val_data,
        callbacks=[TFKerasPruningCallback(trial, "val_accuracy"), StreamlitCallback()],
        verbose=1,  
    )

    # Evaluate the model
    val_loss, val_accuracy = model.evaluate(val_data, verbose=0)

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy  # Update best accuracy
        model.save(best_model_path)  # Save model

        st.write(f"✅ Best model updated with accuracy: {val_accuracy:.4f}")


    return val_accuracy


# Run Optuna Study
def run_study():
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=2)  # Number of trials

    st.subheader("Best trial:")
    trial = study.best_trial
    st.write(f"  Accuracy: {trial.value}")

    save_best_model(study, "./temp_data/data",(64,64), 32)


    return study



# Save the best model and export its code
def save_best_model(study, dataset_dir, target_size, batch_size):
    trial = study.best_trial

    # Preprocess data to get input shape and num_classes
    train_data, val_data = preprocess_data(dataset_dir, target_size, batch_size)
    input_shape = train_data.image_shape
    num_classes = len(train_data.class_indices)

#     # Rebuild the best model using the best hyperparameters
#     best_model = create_model(optuna.trial.FixedTrial(trial.params), input_shape, num_classes)

#     epochs = 10  # Number of epochs
#   # Use GPU if available
#     history = best_model.fit(
#         train_data,
#         epochs=epochs,
#         validation_data=val_data,
#         # callbacks=[TFKerasPruningCallback(trial, "val_accuracy")],
#         verbose=0,  # Disable terminal output
#     )

#     # Save the model as an .h5 file
#     model_path = "models/best_model.h5"
#     best_model.save(model_path)

    
    def generate_model_code(trial_params, input_shape, num_classes):
        """
        Generate Python code for the best model based on the parameters.

        Args:
            trial_params (dict): Hyperparameters of the best trial.
            input_shape (tuple): Shape of the input data.
            num_classes (int): Number of output classes.

        Returns:
            str: Python code for building the model.
        """
        model_code = f"""
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (
        Conv2D, MaxPooling2D, GlobalAveragePooling2D, Flatten, Dense, Dropout, Input, Add, BatchNormalization
    )
    from tensorflow.keras.optimizers import Adam

    inputs = Input(shape={input_shape})
    x = inputs
        """
        # Add CNN blocks
        num_blocks = trial_params['num_blocks']
        for block_idx in range(num_blocks):
            model_code += f"""
    # Block {block_idx + 1}
    for _ in range({trial_params[f'block_{block_idx}_num_conv']}):
        x = Conv2D(
            {trial_params[f'block_{block_idx}_filters']}, 
            (3, 3), 
            padding="same", 
            activation="relu"
        )(x)
    """
            if trial_params[f'block_{block_idx}_use_batchnorm']:
                model_code += "    x = BatchNormalization()(x)\n"

            if trial_params[f'block_{block_idx}_use_residual']:
                model_code += f"""
    residual = Conv2D(
        {trial_params[f'block_{block_idx}_filters']}, 
        (1, 1), 
        padding="same"
    )(x)
    x = Add()([x, residual])
    """

            model_code += "    x = MaxPooling2D(pool_size=(2, 2))(x)\n"

        # Global pooling
        model_code += """
    x = GlobalAveragePooling2D()(x)
    """

        # Fully connected layers
        for _ in range(trial_params['num_dense_layers']):
            model_code += f"""
    x = Dense({trial_params['dense_units']}, activation="relu")(x)
    x = Dropout(0.2)(x)
    """

        # Output layer
        model_code += f"""
    outputs = Dense({num_classes}, activation="softmax")(x)
    model = Model(inputs, outputs)

    # Compile the model using only Adam optimizer
    optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    """
        with open("model_code.py", "w") as f:
            f.write(model_code)


    generate_model_code(trial.params , input_shape , num_classes)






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

        os.makedirs('temp_data', exist_ok=True)  # Temporary folder for data
        data_zip_path = 'temp_data/data.zip'
        os.system(f"gdown --id {drive_link.split('/')[-2]} -O {data_zip_path}")

        shutil.unpack_archive(data_zip_path, 'temp_data/')
        
        study = run_study()

        shutil.rmtree('temp_data')
        
        # print("Temporary data cleared.")
        
        # Provide Download Option
        with open("models/best_model.h5", "rb") as file:
            st.download_button(label="📥 Download Best Trained Model (.h5)", data=file, file_name="trained_model.h5")
        with open("model_code.py", "r") as file:
            st.download_button(label="📥 Download the code file", data=file, file_name="code.py")

        shutil.rmtree('models')
        os.remove("model_code.py")


        st.write("Here are some visualizations:")

        # Use Plotly visualizations with Streamlit
        fig1 = plot_optimization_history(study)
        st.plotly_chart(fig1)  # Use st.plotly_chart for Plotly objects

        fig2 = plot_slice(study)
        st.plotly_chart(fig2)

        fig3 = plot_param_importances(study)
        st.plotly_chart(fig3)
        
        
    else:
        st.error("❌ Invalid Google Drive File Link. Please check the format.")



# # Main Execution
# if __name__ == "__main__":
#     study = run_study()

# https://drive.google.com/file/d/15XL1zw4AAAX6OeAtTuQHcco8jF58ZvuV/view?usp=sharing