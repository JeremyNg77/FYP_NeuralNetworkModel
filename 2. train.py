from ultralytics import YOLO
import torch

# Main execution block for Windows compatibility
if __name__ == '__main__':

    # CUDA check
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    # Model selection
    model = YOLO('yolov8n.pt') 

    # Path to data.yaml
    data_yaml_path = 'FYP.v2-v2.yolov8/data.yaml'

    # Training Arguments
    results = model.train(
        data=data_yaml_path,
        epochs=100,             # How many times to see the data
        imgsz=640,              # Image size
        name='Simulation_Results', # Name for the results folder
    )

    print("Training finished!")

    # Save directory info
    if hasattr(results, 'save_dir'):
         print(f"Your trained model is in: {results.save_dir}/weights/best.pt")
    else:
         print("Check the 'runs/detect/' folder for your results.")