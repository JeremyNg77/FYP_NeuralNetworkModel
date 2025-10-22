from ultralytics import YOLO

# 1. Path to your BEST trained model weights
#    Update this path based on your actual run folder name
model_path = 'runs/detect/Simulation_Results/weights/best.pt'
model = YOLO(model_path)

# 2. Path to the video you want to process
#    Make sure this points to your video file
video_path = 'test_video.mp4' # Assuming it's in the same folder

# 3. Run prediction with real-time display
results = model.predict(
    source=video_path,
    save=True,      # Save the output video file
    conf=0.5,       # Confidence threshold
    show=True       # Display the video frames with boxes in real-time
)

# Access the save directory correctly
save_directory = "Not specified"
if results and isinstance(results, list) and hasattr(results[0], 'save_dir'):
    save_directory = results[0].save_dir
elif hasattr(results, 'save_dir'): # If results is not a list (older versions/different tasks)
    save_directory = results.save_dir

print(f"Prediction complete! Output video saved in {save_directory}")