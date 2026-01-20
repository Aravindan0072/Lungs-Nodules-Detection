pree
import numpy as np
from pathlib import Path
import sys
import traceback

sys.path.append(str(Path(__file__).parent.parent))
from config import *

try:
    from tqdm import tqdm
    USE_TQDM = True
except ImportError:
    print("[INFO] tqdm not found, using basic print progress.")
    USE_TQDM = False


def preprocess_image(image_path):
    """Resize and normalize image, return float32 image or None on failure."""
    try:
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not read image {image_path}")
        
        img = cv2.resize(img, TARGET_SIZE)
        img = img / 255.0  # Normalize to [0, 1]
        return img.astype(np.float32)
    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        traceback.print_exc()
        return None


def process_dataset():
    """Process all raw images and save to processed/ with progress feedback."""
    print("\n[PREPROCESS] Starting dataset processing...")

    # Validate TARGET_SIZE
    if not (isinstance(TARGET_SIZE, tuple) and len(TARGET_SIZE) == 2):
        raise ValueError(f"TARGET_SIZE must be a tuple of (width, height), got: {TARGET_SIZE}")

    print(f"Raw data directory: {RAW_DATA_DIR}")
    print(f"Directory exists: {RAW_DATA_DIR.exists()}")
    print(f"Target size: {TARGET_SIZE}\n")
    
    total_processed = 0
    total_skipped = 0
    class_summary = {}

    for class_name in ['malignant', 'benign', 'normal']:
        class_dir = RAW_DATA_DIR / class_name
        output_dir = PROCESSED_DATA_DIR / class_name

        print(f"\nChecking directory: {class_dir}")
        if not class_dir.exists():
            print(f"Warning: {class_dir} not found - skipping")
            continue

        files = list(class_dir.iterdir())
        print(f"Found {len(files)} items in directory")
        for f in files[:5]:
            print(f"  Sample file: {f.name} (suffix: {f.suffix}, exists: {f.exists()})")

        output_dir.mkdir(parents=True, exist_ok=True)

        processed_count = 0
        skipped_count = 0

        iterator = tqdm(files, desc=f"Processing {class_name}") if USE_TQDM else files

        for img_file in iterator:
            try:
                if img_file.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
                    skipped_count += 1
                    continue

                if not img_file.is_file():
                    print(f"Skipping non-file: {img_file.name}")
                    skipped_count += 1
                    continue

                img = preprocess_image(img_file)
                if img is not None:
                    output_path = output_dir / img_file.name
                    cv2.imwrite(str(output_path), (img * 255).astype(np.uint8))
                    processed_count += 1
                    total_processed += 1
                    if not USE_TQDM and processed_count % 10 == 0:
                        print(f"  {processed_count} images processed...")
                else:
                    skipped_count += 1

            except Exception as e:
                print(f"Failed on {img_file.name}: {str(e)}")
                traceback.print_exc()
                skipped_count += 1

        class_summary[class_name] = {
            "processed": processed_count,
            "skipped": skipped_count
        }
        total_skipped += skipped_count

        if processed_count == 0:
            print(f"\n[WARNING] No valid images processed in {class_dir}")
            print("Possible reasons:")
            print("- No image files with .png/.jpg/.jpeg extensions")
            print("- Files exist but couldn't be read (corrupt or wrong format)")
            print("- Permission issues")
        else:
            print(f"Completed {class_name}: {processed_count} images processed, {skipped_count} skipped")

    print(f"\n[PREPROCESS] Completed!")
    print(f"Total images processed: {total_processed}")
    print(f"Total images skipped: {total_skipped}\n")

    if total_processed == 0:
        print("\nCRITICAL WARNING: No images were processed!")
        print("Please check:")
        print(f"1. Your RAW_DATA_DIR in config.py is correct (currently: {RAW_DATA_DIR})")
        print("2. The directory structure: RAW_DATA_DIR/malignant/, /benign/, /normal/")
        print("3. The directories contain image files with .png, .jpg, or .jpeg extensions")

    print("\nSummary by class:")
    for class_name, stats in class_summary.items():
        print(f" - {class_name}: {stats['processed']} processed, {stats['skipped']} skipped")


if __name__ == '__main__':
    try:
        process_dataset()
    except Exception as e:
        print(f"\n[ERROR] Processing failed: {str(e)}")
        traceback.print_exc()
        sys.exit(1)
