import cv2
import os
import random
import shutil

# Configuration
video_path = '.venv/Videos/plastic_bag.mp4'
output_dir = 'images'
train_dir = os.path.join(output_dir, '.venv/train')
val_dir = os.path.join(output_dir, '.venv/val')
target_image_count = 1000
frame_width, frame_height = 1280, 720
train_ratio = 0.8  # 80% training, 20% validation

# Start and end time in minutes & seconds
start_min, start_sec = 0, 00      # e.g., 2 min 15 sec → 2, 15
end_min, end_sec = 4, 29        # e.g., 16 min 54 sec → 16, 54

# Convert to seconds
start_time = start_min * 60 + start_sec
end_time = end_min * 60 + end_sec

# Ensure output directories exist
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

# Temporary storage for extracted frames
temp_output_dir = 'temp_frames'

# Clear old temp_frames to avoid filename conflicts
if os.path.exists(temp_output_dir):
    shutil.rmtree(temp_output_dir)
os.makedirs(temp_output_dir)

# Load video
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
video_duration = total_frames / fps

# Validate start and end time
if start_time >= end_time or start_time >= video_duration:
    raise ValueError("Invalid start_time or end_time range.")

# Convert time to frame indices
start_frame = int(start_time * fps)
end_frame = int(end_time * fps)

# Move to the start frame
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

# Determine frame interval to match target image count
interval_seconds = (end_time - start_time) / target_image_count
frame_interval = max(1, int(fps * interval_seconds))  # Avoid 0

frame_count = start_frame
extracted_count = 0

print("Extracting frames...")

# Step 1: Save resized frames temporarily
while cap.isOpened() and frame_count <= end_frame:
    ret, frame = cap.read()
    if not ret:
        break

    if (frame_count - start_frame) % frame_interval == 0:
        resized_frame = cv2.resize(frame, (frame_width, frame_height))
        timestamp = frame_count / fps
        timestamp_str = f"{timestamp:.2f}".replace('.', '_')  # Safe filename
        filename = os.path.join(temp_output_dir, f"frame_plastic_bag{timestamp_str}s.jpg")
        cv2.imwrite(filename, resized_frame)
        extracted_count += 1

        if extracted_count >= target_image_count:
            break

    frame_count += 1

cap.release()
cv2.destroyAllWindows()

# Step 2: Shuffle and split
all_images = os.listdir(temp_output_dir)
random.shuffle(all_images)

split_index = int(train_ratio * len(all_images))
train_images = all_images[:split_index]
val_images = all_images[split_index:]

# Step 3: Move images to their directories
print("Organizing into train and val folders...")

for img in train_images:
    shutil.move(os.path.join(temp_output_dir, img), os.path.join(train_dir, img))

for img in val_images:
    shutil.move(os.path.join(temp_output_dir, img), os.path.join(val_dir, img))

# Clean up
os.rmdir(temp_output_dir)

print(f"{len(train_images)} images in 'train/', {len(val_images)} in 'val/'")