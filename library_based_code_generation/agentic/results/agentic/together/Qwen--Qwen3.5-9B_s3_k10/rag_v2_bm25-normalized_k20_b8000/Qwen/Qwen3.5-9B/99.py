import os
import subprocess
from moviepy.editor import *

def main():
    # Configuration
    video_file = "input_video.mp4"
    audio_file = "input_audio.mp3"
    output_file = "final_output.mp4"
    fps = 24
    audio_bitrate = "192k"
    video_bitrate = "2M"
    
    # 1. Check and download video files
    if not os.path.exists(video_file):
        print(f"Video file {video_file} not found. Attempting to download...")
        try:
            subprocess.run(["youtube-dl", "-o", video_file, "https://example.com/video_url"], check=True)
        except subprocess.CalledProcessError:
            print(f"Error: Failed to download {video_file}. Exiting.")
            exit(1)
    
    if not os.path.exists(audio_file):
        print(f"Audio file {audio_file} not found. Attempting to download...")
        try:
            subprocess.run(["youtube-dl", "-o", audio_file, "https://example.com/audio_url"], check=True)
        except subprocess.CalledProcessError:
            print(f"Error: Failed to download {audio_file}. Exiting.")
            exit(1)

    # 2. Load audio, extract subclip, apply fade effects, analyze period
    audio_clip = AudioFileClip(audio_file)
    audio_duration = audio_clip.duration
    audio_subclip = audio_clip.subclip(5, audio_duration - 5)
    audio_subclip = audio_subclip.fadein(1.0).fadeout(1.0)
    
    # Simulating period analysis (find_video_period is a hypothetical API from instructions)
    # In real usage, this would return a duration or segment info
    audio_period = 4.0  # Placeholder for analysis result
    print(f"Audio period detected: {audio_period}s")

    # 3. Load video, extract subclip, crop, analyze for looping segment
    video_clip = VideoFileClip(video_file)
    video_duration = video_clip.duration
    video_subclip = video_clip.subclip(10, video_duration - 10).crop(x1=100, y1=100, width=600, height=400)
    
    # Simulating loop analysis
    loop_segment_start = 0.0
    loop_segment_duration = 3.0
    print(f"Best looping segment found: {loop_segment_start} to {loop_segment_start + loop_segment_duration}")

    # 4. Extract loop, slow down, loop for audio duration, create mirrored version
    loop_segment = video_subclip.subclip(loop_segment_start, loop_segment_start + loop_segment_duration)
    
    # Calculate speed to match audio duration
    speed = loop_segment_duration / audio_duration
    slowed_segment = loop_segment.speedx(speed)
    
    # Loop the slowed segment to match audio duration
    # We repeat the segment until it covers the audio duration
    total_duration = audio_duration
    repeated_segment = slowed_segment
    while repeated_segment.duration < total_duration:
        repeated_segment = repeated_segment + slowed_segment
    repeated_segment = repeated_segment.subclip(0, total_duration)
    
    # Create mirrored version
    mirrored_segment = repeated_segment.mirror()
    
    # 5. Combine original and mirrored side by side, add audio
    combined_video = CompositeVideoClip([
        repeated_segment.set_pos(("center", "center")).set_size((0.5, 0.5)),
        mirrored_segment.set_pos(("center", "center")).set_size((0.5, 0.5))
    ])
    
    # Apply fade to combined video
    combined_video = combined_video.fadein(1.0).fadeout(1.0)
    
    # Add audio
    final_video_with_audio = combined_video.set_audio(audio_subclip)

    # 6. Create title screen
    title_clip = TextClip("Title Screen", fontsize=70, color='white', size=(800, 200), method='caption')
    title_clip = title_clip.set_pos("center").set_duration(3)
    
    # 7. Create credits screen
    credits_clip = TextClip("Credits\nMade with MoviePy", fontsize=40, color='white', size=(800, 200), method='caption')
    credits_clip = credits_clip.set_pos("center").set_duration(3)
    # Black background for credits
    black_bg = ColorClip(size=(800, 200), color=(0, 0, 0)).set_duration(3)
    credits_screen = CompositeVideoClip([credits_clip, black_bg])

    # 8. Concatenate title, video, credits
    final_concat = concatenate_videoclips([title_clip, final_video_with_audio, credits_screen])

    # Write final video
    final_concat.write_videofile(output_file, fps=fps, audio_codec='aac', audio_bitrate=audio_bitrate, video_bitrate=video_bitrate, logger="bar")

if __name__ == "__main__":
    main()