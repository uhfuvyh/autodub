import os
import subprocess
import asyncio
import edge_tts

async def create_audio():
    print("Generating sample audio...")
    text = "Hello! This is a test video. We are testing the pipeline by converting this English video into Hindi."
    communicate = edge_tts.Communicate(text, "en-US-AriaNeural")
    await communicate.save("sample_audio.wav")

def create_video():
    print("Creating sample video...")
    # Create a 5-second blank video with the generated audio
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=640x480", 
        "-i", "sample_audio.wav", "-shortest", "-c:v", "libx264", 
        "-c:a", "aac", "sample_video.mp4"
    ], check=True)
    print("Created sample_video.mp4 successfully.")

if __name__ == "__main__":
    asyncio.run(create_audio())
    create_video()
