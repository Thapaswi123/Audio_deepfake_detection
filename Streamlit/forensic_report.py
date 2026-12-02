import io
from datetime import datetime, timezone
from html import escape

import cv2
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from lime.lime_image import LimeImageExplainer
from matplotlib.lines import Line2D
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as PDFImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from skimage.segmentation import mark_boundaries


CLASS_NAMES = ("real", "fake")
TIMELINE_WINDOW_SECONDS = 2.0
LAST_CONVOLUTION_LAYER = "conv_pw_13_relu"


def create_spectrogram(audio, sample_rate):
    mel_power = librosa.feature.melspectrogram(
        y=audio, sr=sample_rate, n_mels=128
    )
    log_mel = librosa.power_to_db(mel_power, ref=np.max)

    figure, axis = plt.subplots(figsize=(9, 3.6), dpi=120)
    librosa.display.specshow(
        log_mel,
        sr=sample_rate,
        x_axis="time",
        y_axis="mel",
        ax=axis,
    )
    axis.set_title("Mel-frequency spectrogram")
    figure.tight_layout()
    image_buffer = io.BytesIO()
    figure.savefig(image_buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    image_buffer.seek(0)

    display_image = PILImage.open(image_buffer).convert("RGB")
    model_image = np.asarray(
        display_image.resize((224, 224), PILImage.Resampling.BILINEAR)
    )
    return image_buffer.getvalue(), model_image


def lime_explanation(model_image, model, class_index):
    image = model_image.astype(np.float32) / 255.0
    explainer = LimeImageExplainer(verbose=False)
    explanation = explainer.explain_instance(
        image,
        classifier_fn=lambda batch: model.predict(batch, verbose=0),
        labels=(class_index,),
        hide_color=0,
        num_samples=500,
        batch_size=32,
    )
    explained_image, mask = explanation.get_image_and_mask(
        class_index,
        positive_only=False,
        num_features=8,
        hide_rest=False,
    )

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(model_image)
    axes[0].set_title("Input spectrogram")
    axes[1].imshow(mark_boundaries(explained_image, mask))
    axes[1].set_title(f"LIME regions for {CLASS_NAMES[class_index]}")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    image_buffer = io.BytesIO()
    figure.savefig(image_buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    feature_weights = sorted(
        explanation.local_exp[class_index],
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:8]
    return {
        "image": image_buffer.getvalue(),
        "feature_weights": [
            {"region": int(region), "weight": float(weight)}
            for region, weight in feature_weights
        ],
    }


def gradcam_explanation(model_image, model, class_index):
    conv_layer = model.get_layer(LAST_CONVOLUTION_LAYER)
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output],
    )
    image = model_image.astype(np.float32) / 255.0
    image_batch = tf.convert_to_tensor(np.expand_dims(image, axis=0))

    with tf.GradientTape() as tape:
        convolution_output, scores = grad_model(image_batch, training=False)
        class_score = scores[:, class_index]
    gradients = tape.gradient(class_score, convolution_output)
    if gradients is None:
        raise RuntimeError("Grad-CAM could not calculate model gradients.")

    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(
        convolution_output[0] * channel_weights,
        axis=-1,
    )
    heatmap = tf.maximum(heatmap, 0)
    maximum = float(tf.reduce_max(heatmap).numpy())
    if maximum <= 0:
        raise RuntimeError("Grad-CAM produced an empty activation map.")

    heatmap = (heatmap / maximum).numpy()
    heatmap = cv2.resize(
        heatmap,
        (model_image.shape[1], model_image.shape[0]),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap = np.clip(heatmap, 0.0, 1.0)
    color_map = plt.get_cmap("jet")(heatmap)[..., :3]
    overlay = np.clip(image * 0.55 + color_map * 0.45, 0.0, 1.0)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(model_image)
    axes[0].set_title("Input spectrogram")
    axes[1].imshow(overlay)
    axes[1].set_title(f"Grad-CAM for {CLASS_NAMES[class_index]}")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    image_buffer = io.BytesIO()
    figure.savefig(image_buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    return {
        "image": image_buffer.getvalue(),
        "target_class": CLASS_NAMES[class_index],
        "peak_activation": float(np.max(heatmap)),
        "mean_activation": float(np.mean(heatmap)),
        "area_above_half_peak_percent": float(
            np.mean(heatmap >= 0.5) * 100.0
        ),
    }


def classify_timeline(audio, sample_rate, model, progress_callback=None):
    window_samples = int(TIMELINE_WINDOW_SECONDS * sample_rate)
    segments = []
    image_batch = []
    pending_segments = []
    total_samples = len(audio)

    def score_pending():
        if not image_batch:
            return
        scores = model.predict(np.stack(image_batch), verbose=0)
        for segment, result in zip(pending_segments, scores):
            real_score = float(result[0])
            fake_score = float(result[1])
            segment.update(
                {
                    "real_score": real_score,
                    "fake_score": fake_score,
                    "label": CLASS_NAMES[int(np.argmax(result))],
                }
            )
        image_batch.clear()
        pending_segments.clear()

    for start_sample in range(0, total_samples, window_samples):
        end_sample = min(start_sample + window_samples, total_samples)
        chunk = audio[start_sample:end_sample]
        _, model_image = create_spectrogram(chunk, sample_rate)
        image_batch.append(model_image.astype(np.float32) / 255.0)
        segment = {
            "start": start_sample / sample_rate,
            "end": end_sample / sample_rate,
        }
        segments.append(segment)
        pending_segments.append(segment)

        if len(image_batch) == 8:
            score_pending()
        if progress_callback is not None:
            progress_callback(end_sample / total_samples)

    score_pending()
    chart = create_timeline_chart(segments)
    return {
        "segments": segments,
        "chart": chart,
        "window_seconds": TIMELINE_WINDOW_SECONDS,
    }


def create_timeline_chart(segments):
    figure, axis = plt.subplots(figsize=(11, 3.6))
    edges = [segments[0]["start"]]
    edges.extend(segment["end"] for segment in segments)
    fake_scores = [segment["fake_score"] for segment in segments]
    axis.stairs(fake_scores, edges, color="#17365d", linewidth=1.8)
    centers = [
        (segment["start"] + segment["end"]) / 2 for segment in segments
    ]
    axis.scatter(
        centers,
        fake_scores,
        c=[
            "#b42318" if segment["label"] == "fake" else "#14804a"
            for segment in segments
        ],
        s=38,
        zorder=3,
    )
    axis.set_xlim(0, max(segments[-1]["end"], 0.1))
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Raw fake-class score")
    axis.set_title("Fake-class score by two-second model window")
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(
        handles=[
            Line2D([0], [0], color="#17365d", linewidth=1.8, label="Fake-class score"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#b42318", label="Classified fake"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#14804a", label="Classified real"),
        ],
        loc="upper right",
        fontsize=8,
    )
    figure.tight_layout()
    image_buffer = io.BytesIO()
    figure.savefig(image_buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    return image_buffer.getvalue()


def merge_fake_intervals(segments):
    intervals = []
    for segment in segments:
        if segment["label"] != "fake":
            continue
        if intervals and np.isclose(intervals[-1]["end"], segment["start"]):
            intervals[-1]["end"] = segment["end"]
            intervals[-1]["fake_scores"].append(segment["fake_score"])
        else:
            intervals.append(
                {
                    "start": segment["start"],
                    "end": segment["end"],
                    "fake_scores": [segment["fake_score"]],
                }
            )
    return intervals


def build_forensic_pdf(
    filename,
    evidence_hash,
    duration,
    source_sample_rate,
    overall_class,
    overall_scores,
    spectrogram_png,
    lime_result,
    gradcam_result,
    timeline,
):
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.65 * inch,
        title="Audio Forensic Screening Report",
        author="Deepfake Audio Detection with XAI",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=27,
            textColor=colors.HexColor("#142b4a"),
            alignment=TA_CENTER,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#142b4a"),
            spaceBefore=8,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caution",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#6b3f00"),
        )
    )

    story = [
        Spacer(1, 0.5 * inch),
        Paragraph("AUDIO FORENSIC SCREENING REPORT", styles["ReportTitle"]),
        Paragraph(
            "Automated deepfake-audio screening • Evidence summary",
            styles["BodyText"],
        ),
        Spacer(1, 0.2 * inch),
    ]
    report_rows = [
        ["Report generated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")],
        ["Evidence filename", escape(filename)],
        ["SHA-256 of uploaded file", evidence_hash],
        ["Recording duration", f"{duration:.2f} seconds"],
        ["Source sample rate", f"{source_sample_rate:,} Hz"],
        ["Classifier", "Bundled MobileNet-based binary classifier"],
        ["Whole-recording classification", overall_class.upper()],
        ["Raw real-class score", f"{float(overall_scores[0]):.6f}"],
        ["Raw fake-class score", f"{float(overall_scores[1]):.6f}"],
    ]
    story.append(_styled_table(report_rows, (2.1 * inch, 4.9 * inch)))
    story.extend(
        [
            Spacer(1, 0.2 * inch),
            Paragraph("Scope and interpretation", styles["SectionHeading"]),
            Paragraph(
                "This report records an automated model screening result and "
                "visual explanations for the supplied audio file. The classifier "
                "returns two sigmoid scores; they are raw model outputs, not "
                "calibrated probabilities. A model label is not a determination "
                "that an audio recording is genuine or manipulated.",
                styles["BodyText"],
            ),
            Spacer(1, 0.12 * inch),
            Paragraph(
                "<b>Forensic limitation:</b> This is not a certified forensic "
                "opinion. The SHA-256 digest identifies the uploaded bytes but "
                "does not establish provenance, acquisition method, or chain of "
                "custody. Preserve the original evidence and use qualified "
                "forensic review for consequential decisions.",
                styles["Caution"],
            ),
            PageBreak(),
            Paragraph("01  •  Spectral evidence", styles["SectionHeading"]),
            Paragraph(
                "Mel-frequency representation of the mono audio analyzed at "
                "22,050 Hz. The source recording is retained separately by the user.",
                styles["BodyText"],
            ),
            Spacer(1, 0.12 * inch),
            _pdf_image(spectrogram_png, 7.0 * inch, 3.7 * inch),
            Spacer(1, 0.1 * inch),
            Paragraph(
                f"Whole-recording model label: <b>{escape(overall_class.upper())}</b> "
                f"• real score {float(overall_scores[0]):.4f} "
                f"• fake score {float(overall_scores[1]):.4f}",
                styles["BodyText"],
            ),
            PageBreak(),
            Paragraph("02  •  Explainability findings", styles["SectionHeading"]),
            Paragraph(
                "LIME and Grad-CAM visualize different aspects of the model's "
                "response to the spectrogram. Neither method independently "
                "verifies whether audio is synthetic.",
                styles["BodyText"],
            ),
            Spacer(1, 0.12 * inch),
            _pdf_image(lime_result["image"], 7.0 * inch, 3.0 * inch),
            Spacer(1, 0.12 * inch),
            Paragraph("LIME influential region weights", styles["Heading3"]),
            _styled_table(
                [["Region", "Local weight"]]
                + [
                    [str(item["region"]), f"{item['weight']:+.5f}"]
                    for item in lime_result["feature_weights"]
                ],
                (3.5 * inch, 3.5 * inch),
            ),
            Spacer(1, 0.15 * inch),
            Paragraph("Grad-CAM summary", styles["Heading3"]),
            _pdf_image(gradcam_result["image"], 5.2 * inch, 2.1 * inch),
            Paragraph(
                f"Target class: {escape(gradcam_result['target_class'])} • "
                f"Mean normalized activation: "
                f"{gradcam_result['mean_activation']:.4f} • "
                f"Area at or above 50% peak activation: "
                f"{gradcam_result['area_above_half_peak_percent']:.2f}%",
                styles["BodyText"],
            ),
            PageBreak(),
            Paragraph("03  •  Window-based timeline", styles["SectionHeading"]),
            Paragraph(
                f"Each non-overlapping window is {timeline['window_seconds']:.1f} "
                "seconds (the final window may be shorter). A window is labelled "
                "fake when its fake-class score exceeds its real-class score. "
                "This localizes model screening results only; it does not locate "
                "an exact edit or synthesis boundary.",
                styles["BodyText"],
            ),
            Spacer(1, 0.12 * inch),
            _pdf_image(timeline["chart"], 7.0 * inch, 2.6 * inch),
            Paragraph("Windows classified as fake", styles["Heading3"]),
        ]
    )

    fake_intervals = merge_fake_intervals(timeline["segments"])
    if fake_intervals:
        interval_rows = [["Start", "End", "Duration", "Mean fake score"]]
        interval_rows.extend(
            [
                f"{interval['start']:.2f} s",
                f"{interval['end']:.2f} s",
                f"{interval['end'] - interval['start']:.2f} s",
                f"{float(np.mean(interval['fake_scores'])):.4f}",
            ]
            for interval in fake_intervals
        )
        story.append(
            _styled_table(
                interval_rows,
                (1.75 * inch, 1.75 * inch, 1.75 * inch, 1.75 * inch),
            )
        )
    else:
        story.append(
            Paragraph(
                "No window was classified as fake by the model.",
                styles["BodyText"],
            )
        )
    story.extend(
        [
            Spacer(1, 0.18 * inch),
            Paragraph(
                "All displayed segment scores are uncalibrated outputs from the "
                "bundled model. Short-window results can differ from the "
                "whole-recording classification.",
                styles["Caution"],
            ),
        ]
    )

    document.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    return buffer.getvalue()


def _styled_table(rows, column_widths):
    table = Table(rows, colWidths=column_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf0f6")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#142b4a")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEADING", (0, 0), (-1, -1), 11),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8d0d9")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fb")]),
            ]
        )
    )
    return table


def _pdf_image(image_bytes, max_width, max_height):
    image = PILImage.open(io.BytesIO(image_bytes))
    width, height = image.size
    scale = min(max_width / width, max_height / height)
    return PDFImage(
        io.BytesIO(image_bytes),
        width=width * scale,
        height=height * scale,
    )


def _page_footer(canvas, document):
    canvas.saveState()
    page_width, _ = letter
    canvas.setStrokeColor(colors.HexColor("#c8d0d9"))
    canvas.line(0.65 * inch, 0.5 * inch, page_width - 0.65 * inch, 0.5 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#536273"))
    canvas.drawString(0.65 * inch, 0.34 * inch, "Automated screening • Not a certified forensic opinion")
    canvas.drawRightString(page_width - 0.65 * inch, 0.34 * inch, f"Page {document.page}")
    canvas.restoreState()
