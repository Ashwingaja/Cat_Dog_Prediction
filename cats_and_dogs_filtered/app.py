"""Launch the local Gradio app for the trained cat and dog classifier."""

import gradio as gr
import tensorflow as tf

from train_cnn import DATA_DIR, IMAGE_SIZE, MODEL_PATH


model = tf.keras.models.load_model(MODEL_PATH, compile=False)


def predict(photo):
    if photo is None:
        return None

    # The saved model rescales RGB values internally, just as it did in training.
    resized = tf.image.resize(photo, IMAGE_SIZE)
    batch = tf.expand_dims(resized, axis=0)
    dog_probability = float(model(batch, training=False)[0, 0])
    return {"Cat": 1.0 - dog_probability, "Dog": dog_probability}


with gr.Blocks(title="Cat or dog?", analytics_enabled=False) as demo:
    gr.Markdown("# Cat or dog?\nUpload a photo or choose a sample to see the model’s prediction.")
    with gr.Row():
        photo = gr.Image(label="Photo", sources=["upload"], image_mode="RGB", type="numpy", height=350)
        with gr.Column():
            prediction = gr.Label(label="Prediction", num_top_classes=2)
            gr.Examples(
                examples=[
                    str(DATA_DIR / "validation" / "cats" / "cat.2002.jpg"),
                    str(DATA_DIR / "validation" / "dogs" / "dog.2004.jpg"),
                ],
                inputs=photo,
                label="Try a sample",
            )

    photo.change(predict, inputs=photo, outputs=prediction, api_name="predict")


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        share=False,
        theme=gr.themes.Soft(primary_hue="teal", font=["Inter", "Segoe UI", "sans-serif"]),
        css=".gradio-container { max-width: 960px !important; margin: 0 auto; }",
    )
