import hashlib
import io
import os

import librosa
import numpy as np
import streamlit as st
import tensorflow as tf

from forensic_report import (
    build_forensic_pdf,
    classify_timeline,
    create_spectrogram,
    gradcam_explanation,
    lime_explanation,
    merge_fake_intervals,
)


st.set_page_config(
    page_title="Deepfake Audio Detection",
    page_icon="🔎",
    layout="wide",
)

CLASS_NAMES = ("real", "fake")
ANALYSIS_SAMPLE_RATE = 22050


@st.cache_resource
def load_saved_model():
    model_path = os.path.join(os.path.dirname(__file__), "saved_model", "model")
    return tf.keras.models.load_model(model_path)


def load_audio(audio_bytes):
    audio, source_sample_rate = librosa.load(
        io.BytesIO(audio_bytes), sr=None, mono=True
    )
    if audio.size == 0:
        raise ValueError("The uploaded WAV file contains no audio samples.")
    if source_sample_rate != ANALYSIS_SAMPLE_RATE:
        audio = librosa.resample(
            audio,
            orig_sr=source_sample_rate,
            target_sr=ANALYSIS_SAMPLE_RATE,
        )
    return audio, source_sample_rate


def main():
    page = st.sidebar.selectbox("App Selections", ["Homepage", "About"])
    if page == "About":
        about()
        return

    st.title("Deepfake Audio Detection using XAI")
    st.caption(
        "Upload a WAV file for an automated screening assessment and downloadable "
        "forensic-style report."
    )

    uploaded_file = st.file_uploader("Select an audio file", type=["wav"])
    if uploaded_file is None:
        st.info("Upload a WAV file to begin.")
        return

    audio_bytes = uploaded_file.getvalue()
    evidence_hash = hashlib.sha256(audio_bytes).hexdigest()

    try:
        audio, source_sample_rate = load_audio(audio_bytes)
    except (ValueError, RuntimeError, EOFError) as error:
        st.error(f"Could not read the uploaded WAV file: {error}")
        return

    duration = len(audio) / ANALYSIS_SAMPLE_RATE
    audio_column, summary_column = st.columns([1, 1])
    with audio_column:
        st.subheader("Audio evidence")
        st.audio(audio_bytes, format="audio/wav")
        st.caption(f"File: {uploaded_file.name}")
    with summary_column:
        st.subheader("File details")
        st.write(f"Duration: {duration:.2f} seconds")
        st.write(f"Source sample rate: {source_sample_rate:,} Hz")
        st.write(f"Channels analyzed: 1 (mono)")

    model = load_saved_model()
    spectrogram_png, model_image = create_spectrogram(
        audio, ANALYSIS_SAMPLE_RATE
    )
    scores = model.predict(
        np.expand_dims(model_image.astype(np.float32) / 255.0, axis=0),
        verbose=0,
    )[0]
    predicted_class = int(np.argmax(scores))

    st.subheader("Whole-recording screening result")
    result_column, scores_column = st.columns([1, 2])
    with result_column:
        st.metric("Model classification", CLASS_NAMES[predicted_class].upper())
    with scores_column:
        st.write(
            f"Model scores — real: {scores[0]:.4f} | fake: {scores[1]:.4f}"
        )
    st.caption(
        "Scores are the model's raw sigmoid outputs; they are not calibrated "
        "probabilities or a definitive finding of authenticity."
    )

    st.subheader("Mel spectrogram")
    st.image(spectrogram_png, use_container_width=True)

    if st.session_state.get("active_evidence_hash") != evidence_hash:
        st.session_state["active_evidence_hash"] = evidence_hash
        st.session_state["forensic_report"] = None

    if st.button("Generate professional forensic report", type="primary"):
        progress = st.progress(5, text="Generating LIME explanation...")
        lime_result = lime_explanation(model_image, model, predicted_class)
        progress.progress(15, text="Generating Grad-CAM explanation...")
        gradcam_result = gradcam_explanation(model_image, model, predicted_class)
        progress.progress(30, text="Scoring audio timeline...")

        def update_timeline_progress(fraction):
            progress.progress(
                30 + int(fraction * 55),
                text=f"Scoring audio timeline... {fraction:.0%}",
            )

        with st.spinner("Building the PDF report..."):
            timeline = classify_timeline(
                audio,
                ANALYSIS_SAMPLE_RATE,
                model,
                progress_callback=update_timeline_progress,
            )
            report_pdf = build_forensic_pdf(
                filename=uploaded_file.name,
                evidence_hash=evidence_hash,
                duration=duration,
                source_sample_rate=source_sample_rate,
                overall_class=CLASS_NAMES[predicted_class],
                overall_scores=scores,
                spectrogram_png=spectrogram_png,
                lime_result=lime_result,
                gradcam_result=gradcam_result,
                timeline=timeline,
            )
            st.session_state["forensic_report"] = {
                "evidence_hash": evidence_hash,
                "pdf": report_pdf,
                "lime": lime_result,
                "gradcam": gradcam_result,
                "timeline": timeline,
            }
        progress.progress(100, text="Forensic report is ready.")

    report = st.session_state.get("forensic_report")
    if report and report["evidence_hash"] == evidence_hash:
        st.divider()
        st.subheader("Explainability and timeline findings")
        lime_column, gradcam_column = st.columns(2)
        with lime_column:
            st.markdown("**LIME — local superpixel explanation**")
            st.image(report["lime"]["image"], use_container_width=True)
            st.caption(
                "Highlights spectrogram regions that influenced this clip's "
                "model output. This is a local explanation, not proof of synthesis."
            )
        with gradcam_column:
            st.markdown("**Grad-CAM — model activation map**")
            st.image(report["gradcam"]["image"], use_container_width=True)
            st.caption(
                "Activation map from the bundled classifier's final convolution "
                "layer. Highlighted regions are not independently validated cues."
            )

        st.markdown("**Window-based fake-score timeline**")
        st.write(
            f"Analyzed in non-overlapping {report['timeline']['window_seconds']}-second "
            "windows. A window is flagged when the model's fake score exceeds its "
            "real score."
        )
        st.image(report["timeline"]["chart"], use_container_width=True)
        flagged = merge_fake_intervals(report["timeline"]["segments"])
        if flagged:
            st.write(
                "Contiguous intervals classified as fake: "
                + ", ".join(
                    f"{item['start']:.2f}–{item['end']:.2f}s "
                    f"(mean fake score {np.mean(item['fake_scores']):.3f})"
                    for item in flagged
                )
            )
        else:
            st.write("No windows were classified as fake by this model.")
        st.warning(
            "Timeline windows are coarse model assessments, not exact edit or "
            "synthesis boundaries. This automated report is for screening and "
            "does not replace qualified forensic examination or chain of custody."
        )
        st.download_button(
            "Download PDF forensic report",
            data=report["pdf"],
            file_name=f"{os.path.splitext(uploaded_file.name)[0]}_forensic_report.pdf",
            mime="application/pdf",
            type="primary",
        )


def about():
    st.title("About this project")
    st.markdown(
        "This application classifies Mel spectrograms with a bundled "
        "MobileNet-based model and provides LIME and Grad-CAM visual explanations. "
        "The forensic-style report records the uploaded file's SHA-256 digest, "
        "whole-recording screening result, evidence images, and non-overlapping "
        "window scores."
    )
    st.info(
        "Model predictions and explainability visualizations are experimental "
        "screening aids. They are not calibrated probabilities or a certified "
        "forensic opinion."
    )


if __name__ == "__main__":
    main()
