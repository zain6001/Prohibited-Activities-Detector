"""Training script for cigarette and vape detection"""

import sys
from pathlib import Path
from ultralytics import YOLO



# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config_loader import ConfigLoader
from src.utils.logger import setup_logger


def prepare_dataset_yaml(config_loader: ConfigLoader) -> str:
    """Prepare dataset YAML file for YOLO training"""
    dataset_config = config_loader.get_section('dataset')

    dataset_yaml_content = f"""
# Cigarette and Vape Detection Dataset
path: {Path.cwd() / dataset_config['path']}
train: {dataset_config['train']}
val: {dataset_config['val']}

# Classes
nc: {dataset_config['nc']}
names: {dataset_config['names']}
"""

    # Save dataset YAML
    dataset_yaml_path = Path('config/dataset.yaml')
    dataset_yaml_path.parent.mkdir(exist_ok=True)

    with open(dataset_yaml_path, 'w') as f:
        f.write(dataset_yaml_content)

    return str(dataset_yaml_path)


def train_model():
    """Train YOLO model for cigarette and vape detection"""
    logger = setup_logger("train")
    logger.info("Starting training process...")

    # Check GPU availability
    try:
        import torch
        if torch.cuda.is_available():
            logger.info(f"GPU Available: {torch.cuda.get_device_name(0)}")
            logger.info(f"CUDA Version: {torch.version.cuda}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        else:
            logger.warning("GPU not available! Training will use CPU (slower)")
    except Exception as e:
        logger.warning(f"Could not check GPU: {e}")

    # Load configuration
    config_loader = ConfigLoader()

    # Get training config
    model_type = config_loader.get('model.type', 'yolov8n')
    epochs = config_loader.get('train.epochs', 100)
    batch_size = config_loader.get('train.batch_size', 16)
    imgsz = config_loader.get('train.imgsz', 640)
    device = config_loader.get('train.device', 'cpu')
    patience = config_loader.get('train.patience', 50)
    save_period = config_loader.get('train.save_period', 10)


    logger.info(f"Model: {model_type}, Epochs: {epochs}, Batch: {batch_size}")
    logger.info(f"Device setting from config: {device}")

    # Verify device
    if device == 0 or device == '0':
        try:
            import torch
            if torch.cuda.is_available():
                logger.info("✓ GPU will be used for training!")
            else:
                logger.error("✗ GPU requested but not available! Falling back to CPU")
                device = 'cpu'
        except:
            logger.error("✗ Could not verify GPU, using CPU")
            device = 'cpu'
    else:
        logger.info("CPU mode selected")

    # Prepare dataset configuration
    dataset_yaml = prepare_dataset_yaml(config_loader)
    logger.info(f"Dataset config created: {dataset_yaml}")

    # Load model
    model = YOLO(f'{model_type}.pt')
    logger.info(f"Loaded pretrained {model_type} model")

    # Train model
    try:
        results = model.train(
            data=dataset_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            device=device,
            patience=patience,
            save_period=save_period,
            project='runs/train',
            name='cigarette_vape_detector',
            exist_ok=True,
            verbose=True
        )

        logger.info("Training completed successfully!")
        logger.info(f"Results saved in: runs/train/cigarette_vape_detector")

        # Validate model
        metrics = model.val()
        logger.info(f"Validation mAP50: {metrics.box.map50:.4f}")
        logger.info(f"Validation mAP50-95: {metrics.box.map:.4f}")

    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    train_model()

