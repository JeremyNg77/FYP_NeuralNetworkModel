from ultralytics import YOLO

# 1. Path to BEST trained model weights
model_path = 'runs/detect/Simulation_Results/weights/best.pt'
model = YOLO(model_path)

# 2. Path to test video
video_path = 'test_video.mp4' 

# 3. Running prediction with real-time display
results = model.predict(
    source=video_path,
    save=True,      # Save the output video file
    conf=0.5,       # Confidence threshold
    show=True       # Run detection in real-time
)

# Save directory info
save_directory = "Not specified"
if results and isinstance(results, list) and hasattr(results[0], 'save_dir'):
    save_directory = results[0].save_dir
elif hasattr(results, 'save_dir'): 
    save_directory = results.save_dir

print(f"Prediction complete! Output video saved in {save_directory}")