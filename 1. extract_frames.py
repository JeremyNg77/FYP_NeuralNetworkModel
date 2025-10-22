import cv2
import os

# --- Configuration ---
VIDEO_PATH = "test_video.mp4"  # Path to your powder coating video
OUTPUT_FOLDER = "dataset_images1"  # Folder to save the frames
FRAME_SKIP = 300  # Save one frame every 30 frames. Adjust this number!
# ---------------------

# Create the output folder if it doesn't exist
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# Open the video
cap = cv2.VideoCapture(VIDEO_PATH)

count = 0
frame_number = 0

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        # Video has ended
        break

    if frame_number % FRAME_SKIP == 0:
        # This is a frame we want to save
        image_name = f"frame_{count:06d}.jpg"
        save_path = os.path.join(OUTPUT_FOLDER, image_name)

        cv2.imwrite(save_path, frame)
        print(f"Saved {save_path}")
        count += 1

    frame_number += 1

cap.release()
print(f"Done. Extracted {count} frames.")