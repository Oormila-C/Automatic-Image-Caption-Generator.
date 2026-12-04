
import streamlit as st
import torch
import asyncio
import io

from PIL import Image, ImageEnhance
from transformers import BlipProcessor, BlipForConditionalGeneration
from googletrans import Translator
from gtts import gTTS

st.set_page_config(
    page_title="AI Image Caption Generator",
    page_icon="📷",
    layout="centered"
)

# Load BLIP model only once
@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    model.eval()
    return processor, model


# Image preprocessing
def preprocess_image(image):
    image = image.convert("RGB")
    image = ImageEnhance.Contrast(image).enhance(1.5)
    image = image.resize((384, 384))
    return image


# Generate caption
def generate_caption(image, mode, processor, model):

    inputs = processor(image, return_tensors="pt")

    with torch.inference_mode():

        if mode == "greedy":
            output = model.generate(
                **inputs,
                num_beams=1,
                do_sample=False,
                max_new_tokens=40
            )

        else:
            output = model.generate(
                **inputs,
                num_beams=5,
                early_stopping=True,
                max_new_tokens=40
            )

    return processor.decode(
        output[0],
        skip_special_tokens=True
    )


# Translate caption
async def translate_caption(text, lang):
    async with Translator() as translator:
        result = await translator.translate(text, dest=lang)
        return result.text


# Streamlit frontend
st.title("📷 Automatic Image Caption Generator")

st.write(
    "Upload an image and generate captions using the BLIP model."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

languages = {
    "English": "en",
    "Tamil": "ta",
    "French": "fr"
}

language = st.selectbox(
    "Select Language",
    list(languages.keys())
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image")

    if st.button("Generate Caption"):

        with st.spinner("Generating captions..."):

            processor, model = load_model()

            processed_image = preprocess_image(image)

            greedy_caption = generate_caption(
                processed_image,
                "greedy",
                processor,
                model
            )

            beam_caption = generate_caption(
                processed_image,
                "beam",
                processor,
                model
            )

        st.subheader("Greedy Search Caption")
        st.write(greedy_caption)

        st.subheader("Beam Search Caption")
        st.write(beam_caption)

        lang = languages[language]
        translated_caption = beam_caption

        try:
            if lang != "en":
                translated_caption = asyncio.run(
                    translate_caption(beam_caption, lang)
                )

            st.subheader("Final Caption")
            st.success(translated_caption)

            # Text-to-speech
            audio = io.BytesIO()

            tts = gTTS(
                text=translated_caption,
                lang=lang
            )

            tts.write_to_fp(audio)
            audio.seek(0)

            st.subheader("Listen to Caption")
            st.audio(audio, format="audio/mp3")

        except Exception as e:
            st.warning(
                f"Translation or audio unavailable: {e}"
            )
