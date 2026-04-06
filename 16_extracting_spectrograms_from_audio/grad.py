#!/usr/bin/env python
import gradio as gr
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

AUDIO_DIR = Path(__file__).parent.parent / 'audio_resources'


def generate_spectrogram(audio_path, frame_size, hop_size, y_axis):
    if audio_path is None:
        raise gr.Error("Please upload or record some audio first.")

    y, sr = librosa.load(audio_path)

    # STFT -> power spectrogram (matches notebook)
    S = librosa.stft(y, n_fft=frame_size, hop_length=hop_size)
    Y = np.abs(S) ** 2

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Linear scale
    img1 = librosa.display.specshow(Y, sr=sr, hop_length=hop_size, x_axis='time', y_axis=y_axis, ax=axes[0])
    axes[0].set_title("Power Spectrogram (linear)")
    fig.colorbar(img1, ax=axes[0], format='%+2.f')

    # dB (log) scale
    Y_db = librosa.power_to_db(Y)
    img2 = librosa.display.specshow(Y_db, sr=sr, hop_length=hop_size, x_axis='time', y_axis=y_axis, ax=axes[1])
    axes[1].set_title("Power Spectrogram (dB)")
    fig.colorbar(img2, ax=axes[1], format='%+2.f')

    plt.tight_layout()
    return fig


with gr.Blocks(title="Spectrogram Generator") as demo:
    gr.Markdown("# Spectrogram Generator")

    with gr.Row():
        audio_input = gr.Audio(type="filepath", label="Upload or Record Audio")

    with gr.Row():
        frame_size = gr.Slider(minimum=256, maximum=4096, value=2048, step=256,
                               label="Frame Size (n_fft)")
        hop_size = gr.Slider(minimum=64, maximum=1024, value=512, step=64,
                             label="Hop Size")
        y_axis = gr.Dropdown(choices=["linear", "log"], value="linear",
                             label="Y-Axis Scale")

    generate_btn = gr.Button("Generate", variant="primary")
    plot_output = gr.Plot(label="Spectrogram")

    gr.Examples(
        examples=[
            [str(AUDIO_DIR / "scale.wav"), 2048, 512, "linear"],
            [str(AUDIO_DIR / "debussy.wav"), 2048, 512, "linear"],
            [str(AUDIO_DIR / "redhot.wav"), 2048, 512, "linear"],
            [str(AUDIO_DIR / "duke.wav"), 2048, 512, "linear"],
        ],
        inputs=[audio_input, frame_size, hop_size, y_axis],
        label="Example Audio Files",
    )

    generate_btn.click(
        fn=generate_spectrogram,
        inputs=[audio_input, frame_size, hop_size, y_axis],
        outputs=plot_output,
    )

demo.launch(share=True)
