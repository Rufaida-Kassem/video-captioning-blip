# Video Captioning with BLIP

Turns a short video into a captioned, narrated one.

![Demo](assets/demo.gif)

## Pipeline

1. Sample one frame every 4 seconds
2. Caption each frame with [BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base)
3. Optionally rewrite the captions with Gemini 2.5 Flash
4. Burn the captions into the video with OpenCV and MoviePy
5. Add a gTTS voiceover over the lowered original audio

## Architecture

```mermaid
flowchart TD
    A[Input video] --> B[Sample a frame every 4 s]
    B --> C[BLIP captioning]
    C -. optional .-> D[Gemini rewrite]
    C --> E[Burn subtitles: OpenCV + MoviePy]
    D --> E
    E -. optional .-> F[gTTS voiceover mixed with original audio]
    E --> G[Output video]
    F --> G
```

## Usage

```bash
pip install -r requirements.txt
python caption_video.py input.mp4 -o output.mp4
```

For Gemini rewriting, set `GOOGLE_API_KEY` and add `--refine`. Use `--no-voice` to skip narration.

Or open `notebooks/video_captioning.ipynb` in Google Colab.

## Limitations

- BLIP sees one frame at a time, so it has no sense of motion or story.
- It can misidentify subjects. In the sample video, pandas are sometimes called polar bears.
- Gemini receives only the text, so it cannot correct what BLIP got wrong visually.
- Narration longer than the interval can overlap the next line or be cut off at the end.
- gTTS and Gemini need internet access and send the caption text to Google.
