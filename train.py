from ultralytics import YOLO
import torch
import os

def main():

    print("\n========== GPU CHECK ==========\n")

    if torch.cuda.is_available():

        print("CUDA Available : TRUE")
        print("GPU Name       :", torch.cuda.get_device_name(0))
        print("GPU Count      :", torch.cuda.device_count())

    else:

        print("CUDA NOT AVAILABLE")
        print("Training will run on CPU")

    # Create folders
    os.makedirs("models", exist_ok=True)

    # Load model
    model = YOLO("yolov8m.pt")

    # Train
    model.train(

        data="dataset/data.yaml",

        epochs=100,
        imgsz=640,
        batch=8,

        device=0,

        workers=0,

        cache=False,

        amp=True,

        optimizer="AdamW",

        lr0=0.001,

        cos_lr=True,

        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,

        degrees=10,
        translate=0.1,
        scale=0.5,
        shear=2,

        fliplr=0.5,
        mosaic=1.0,
        mixup=0.2,

        val=True,

        save=True,

        patience=20,

        project="runs",
        name="ppe_training",

        verbose=True
    )

    print("\n====================================")
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("====================================")

    print("\nBest Model:")
    print("runs/ppe_training/weights/best.pt")


if __name__ == "__main__":
    main()