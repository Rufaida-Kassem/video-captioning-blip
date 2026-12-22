"""Caption a video with BLIP, optionally polish with Gemini, and add a gTTS voiceover."""
import argparse
import json
import os
import tempfile

from moviepy.editor import AudioFileClip, CompositeAudioClip, VideoFileClip


def sample_frames(video, interval):
    """Return {timestamp: PIL image}, one every `interval` seconds."""
    from PIL import Image

    times = [i * interval for i in range(int(video.duration // interval) + 1)]
    return {t: Image.fromarray(video.get_frame(t)) for t in times if t < video.duration}


def blip_captions(frames):
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    name = "Salesforce/blip-image-captioning-base"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = BlipProcessor.from_pretrained(name)
    model = BlipForConditionalGeneration.from_pretrained(name).to(device)

    captions = {}
    for t, image in frames.items():
        inputs = processor(image, return_tensors="pt").to(device)
        out = model.generate(**inputs, max_new_tokens=30)
        captions[t] = processor.decode(out[0], skip_special_tokens=True)
        print(f"{t:>6.1f}s  {captions[t]}")
    return captions


def refine_with_gemini(captions):
    from google import genai

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    keyed = {str(t): text for t, text in captions.items()}
    prompt = (
        "Rewrite each video frame description as natural narration under 12 words. "
        "Return only a JSON object with the same keys.\n" + json.dumps(keyed)
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    refined = json.loads(response.text)
    return {t: refined.get(str(t), text) for t, text in captions.items()}


def wrap(text, max_width, scale, thickness):
    import cv2

    lines, line = [], ""
    for word in text.split():
        test = f"{line} {word}".strip()
        if line and cv2.getTextSize(test, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] > max_width:
            lines.append(line)
            line = word
        else:
            line = test
    return lines + [line]


def draw_caption(frame, text, scale=0.8, thickness=2):
    import cv2

    h, w, _ = frame.shape
    lines = wrap(text, w - 40, scale, thickness)
    line_height = int(35 * scale) + 10
    top = h - (len(lines) * line_height + 20)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, top), (w, h), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    for i, line in enumerate(lines):
        text_w = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
        origin = ((w - text_w) // 2, top + 30 + i * line_height)
        cv2.putText(img, line, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return img


def render(video, captions, interval, output, voiceover=True):
    def add_overlay(get_frame, t):
        text = captions.get(int(t // interval) * interval, "")
        frame = get_frame(t)
        return draw_caption(frame, text) if text else frame

    result = video.fl(add_overlay)

    with tempfile.TemporaryDirectory() as tmp:
        if voiceover:
            from gtts import gTTS

            tracks = [video.audio.volumex(0.2)] if video.audio else []
            for t, text in captions.items():
                path = os.path.join(tmp, f"tts_{t}.mp3")
                gTTS(text=text, lang="en").save(path)
                tracks.append(AudioFileClip(path).set_start(t).volumex(1.2))
            result = result.set_audio(CompositeAudioClip(tracks).set_duration(video.duration))
        result.write_videofile(output, codec="libx264", audio_codec="aac", fps=video.fps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="path to the input video")
    parser.add_argument("-o", "--output", default="captioned.mp4")
    parser.add_argument("--interval", type=int, default=4, help="seconds between captions")
    parser.add_argument("--refine", action="store_true", help="rewrite captions with Gemini")
    parser.add_argument("--no-voice", action="store_true", help="skip the voiceover")
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be at least 1")

    video = VideoFileClip(args.input)
    captions = blip_captions(sample_frames(video, args.interval))
    if args.refine:
        captions = refine_with_gemini(captions)
    render(video, captions, args.interval, args.output, voiceover=not args.no_voice)
    video.close()


if __name__ == "__main__":
    main()
