from ultralytics import YOLO
import cv2

def main():
    # 1️⃣ Load pretrained YOLOv8n model (auto-downloads on first run)
    model = YOLO("yolov8n.pt")

    # 2️⃣ Specify your video file (must be in the same folder)
    video_path = "test_video.mp4"  # 👈 change this to your actual file name

    # 3️⃣ Run object detection on the video and save the output
    results = model.predict(
        source=video_path,
        show=True,           # display video with detections (press 'q' to quit)
        save=True,           # save output video in 'runs/detect/predict'
        conf=0.5,            # confidence threshold (optional)
        device='cuda'             # use GPU if available, else CPU
    )

    # 4️⃣ Optional: print where the output video is saved
    print(f"\n✅ Detection complete! Output saved to: {results[0].save_dir}")

if __name__ == "__main__":
    main()