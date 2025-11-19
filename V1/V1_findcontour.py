import os
import time
import numpy as np
import torch
import SimpleITK as sitk
from skimage.measure import find_contours
from skimage.draw import polygon
from pathlib import Path  # Import pathlib for modern path handling
import csv
from scipy.ndimage import center_of_mass

# (Make sure to import your CoTrackerPredictor here)
from cotracker.predictor import CoTrackerPredictor 

# --- 1. Load 3D MHA Video ---
def load_data_mha(file_path):
    """
    Loads a single 3D .MHA file (sitk reads as [w, h, t])
    and processes it into a 5D PyTorch Tensor [b, t, c, h, w].
    This tensor is UN-NORMALIZED.
    """
    image = sitk.ReadImage(file_path)
    data = sitk.GetArrayFromImage(image)
    data = data.transpose(2, 1, 0) # t, h, w
    data = np.expand_dims(data, axis=1) # [t, z, h, w]
    data = np.stack([data]*3, axis=-1) # [t, z, h, w, c]
    data = data.astype(np.float32)
    tensor = torch.from_numpy(data).float()
    tensor = tensor.permute(1, 0, 4, 2, 3) 
    return tensor

# --- 2. Get Contour from a Mask ---
def get_contour_from_mask(mask, level=0.5):
    """
    Finds the longest contour in a 2D binary mask.
    """
    contours = find_contours(mask, level=level)
    if not contours:
        return None
    return max(contours, key=len) 

# --- 3. Load and Align the Label ---
def load_and_align_label(video_path, label_path):
    """
    Loads and resamples the label to align with the video.
    Finds the frame index and contour points.
    Returns:
        contour_points (np.array): [N, 2] array of (w, h) coords.
        label_frame_index (int): The frame number of the label.
    """
    # print("Loading and aligning label...") # Quieter for batch
    video_image = sitk.ReadImage(str(video_path))
    label_image = sitk.ReadImage(str(label_path))
    
    resampled_label_image_3D = sitk.Resample(
        label_image, video_image, sitk.Transform(),
        sitk.sitkNearestNeighbor, 0.0, label_image.GetPixelID()
    )
    
    resampled_mask_3D_array = sitk.GetArrayFromImage(resampled_label_image_3D)
    
    frame_sums = np.sum(resampled_mask_3D_array, axis=(0, 1))
    label_frame_index = np.argmax(frame_sums)
    
    if frame_sums[label_frame_index] == 0:
        raise ValueError("Could not find any labeled pixels in any frame.")
        
    resampled_mask_2D_array = resampled_mask_3D_array[:, :, label_frame_index]
    resampled_mask_2D_array = (resampled_mask_2D_array > 0).astype(np.float32)
    
    contour_points = get_contour_from_mask(resampled_mask_2D_array)
    
    if contour_points is None:
        raise ValueError("Found label pixels but could not extract contour.")
        
    return contour_points, label_frame_index

# --- 4. Normalize Video for CoTracker Model ---
def normalize_video_for_model(video_tensor):
    """
    Normalizes the 5D video tensor (0-255) for the CoTracker model.
    """
    # print("Normalizing video tensor for CoTracker...") # Quieter for batch
    video_cpu = video_tensor.cpu().numpy()
    video_frames = video_cpu[0, :, 0, :, :]
    
    norm_frames_for_model = []
    for frame in video_frames:
        p1, p99 = np.percentile(frame, 1), np.percentile(frame, 99)
        frame_windowed = np.clip(frame, p1, p99)
        if p99 - p1 > 0:
            frame_normalized = 255.0 * (frame_windowed - p1) / (p99 - p1)
        else:
            frame_normalized = np.zeros_like(frame_windowed)
        norm_frames_for_model.append(frame_normalized)
        
    norm_video_np = np.stack(norm_frames_for_model, axis=0)
    norm_video_np = np.expand_dims(norm_video_np, axis=0) 
    norm_video_np = np.stack([norm_video_np]*3, axis=2) 
    
    return torch.from_numpy(norm_video_np).float().cuda()

# --- 5. Prepare Query Points for CoTracker ---
def prepare_queries(contour_points, label_frame_index, num_points=100):
    """
    Formats the contour points into a query tensor for CoTracker.
    """
    w_coords = contour_points[:, 0] 
    h_coords = contour_points[:, 1]
    t_coords = np.full(len(contour_points), label_frame_index)
    
    queries_np = np.stack([t_coords, h_coords, w_coords], axis=1)
    
    if len(queries_np) > num_points:
        indices = np.linspace(0, len(queries_np) - 1, num_points, dtype=int)
        queries_np = queries_np[indices]
        
    queries_tensor = torch.from_numpy(queries_np).float().cuda()
    return queries_tensor.unsqueeze(0) 

# --- 6. Save Final Tracked Mask ---
def save_tracked_mask_mha(pred_tracks_np, video_path, output_path):
    """
    Saves the final tracked mask as a new .mha file,
    copying metadata from the original video.
    """
    # Load original video to get its size
    original_video_itk = sitk.ReadImage(str(video_path))
    
    # GetSize() returns (t, h, w)
    num_frames, h, w = original_video_itk.GetSize()
        
    if pred_tracks_np.shape[0] != num_frames:
        print(f"Warning: Track frames ({pred_tracks_np.shape[0]}) != file frames ({num_frames}).")
        num_frames = pred_tracks_np.shape[0]
        
    print(f"Creating 3D mask with size: (t={num_frames}, h={h}, w={w})...")
    
    # Create mask array in (t, h, w) order
    all_masks_np = np.zeros((num_frames, h, w), dtype=np.uint8)
    
    for t in range(num_frames):
        points_for_frame = pred_tracks_np[t]
        
        # Clip coordinates
        y_coords = np.clip(points_for_frame[:, 0], 0, h - 1) 
        x_coords = np.clip(points_for_frame[:, 1], 0, w - 1)
        
        # Draw the filled polygon
        rr, cc = polygon(y_coords, x_coords, shape=(h, w))
        all_masks_np[t, rr, cc] = 1
        
    # Transpose [t, h, w] to [w, h, t] to match sitk.GetImageFromArray
    all_masks_transposed = all_masks_np.transpose(2, 1, 0)
    
    mask_image_itk = sitk.GetImageFromArray(all_masks_transposed)
    
    # Manually copy metadata (Origin, Spacing, Direction)
    # This avoids the size mismatch error from CopyInformation()
    mask_image_itk.SetOrigin(original_video_itk.GetOrigin())
    mask_image_itk.SetSpacing(original_video_itk.GetSpacing())
    mask_image_itk.SetDirection(original_video_itk.GetDirection())
    
    print(f"Saving tracked mask to: {output_path}")
    sitk.WriteImage(mask_image_itk, str(output_path))
    print("Save complete.")

#Benchmark_functions
def calculate_dice_score(predicted_mask_path, ground_truth_mask_path):
    """
    Loads, aligns, and computes the 3D Dice Score between two masks.
    """
    
    # Load our predicted mask (this is the reference grid)
    pred_mask_itk = sitk.ReadImage(str(predicted_mask_path))
    
    # Load the ground truth mask
    gt_mask_itk = sitk.ReadImage(str(ground_truth_mask_path))
    
    # Resample the ground truth mask to match the predicted mask's grid
    # This ensures they are perfectly aligned for comparison
    gt_mask_aligned = sitk.Resample(
        gt_mask_itk, pred_mask_itk, sitk.Transform(),
        sitk.sitkNearestNeighbor, 0.0, gt_mask_itk.GetPixelID()
    )
    
    # Get arrays (they are now guaranteed to be the same size)
    # Binarize them (set to True/False)
    pred_arr = sitk.GetArrayFromImage(pred_mask_itk) > 0
    gt_arr = sitk.GetArrayFromImage(gt_mask_aligned) > 0
    
    # Calculate Dice
    # (np.sum(pred_arr & gt_arr) is the intersection)
    intersection = np.sum(pred_arr & gt_arr)
    total_sum = np.sum(pred_arr) + np.sum(gt_arr)
    
    if total_sum == 0:
        # Both masks are empty, which is a perfect match
        return 1.0
        
    # Dice = 2 * (Intersection) / (Total Sum)
    dice_score = (2.0 * intersection) / (total_sum + 1e-6) # Add epsilon
    
    return dice_score

def calculate_95_hausdorff(predicted_mask_path, ground_truth_mask_path):
    """
    Loads, aligns, and computes the 95th percentile Hausdorff Distance.
    
    This metric measures the 95th percentile of the distances from
    the surface of mask A to the closest point on the surface of mask B,
    and vice-versa.
    """
    
    # 1. Load masks
    pred_mask_itk = sitk.ReadImage(str(predicted_mask_path), sitk.sitkUInt8)
    gt_mask_itk = sitk.ReadImage(str(ground_truth_mask_path), sitk.sitkUInt8)
    
    # 2. Align ground truth to the predicted mask's grid
    gt_mask_aligned = sitk.Resample(
        gt_mask_itk, pred_mask_itk, sitk.Transform(),
        sitk.sitkNearestNeighbor, 0.0, gt_mask_itk.GetPixelID()
    )
    
    # 3. Get the surface (contour) of each 3D mask
    pred_surface = sitk.BinaryContour(pred_mask_itk, backgroundValue=0)
    gt_surface = sitk.BinaryContour(gt_mask_aligned, backgroundValue=0)
    
    # 4. Get the distance maps
    # We calculate the distance from *every* pixel in the volume
    # to the nearest pixel on the surface.
    # We must use the original (non-contoured) masks here.
    # useImageSpacing=True is critical for physical distance in mm.
    gt_dist_map = sitk.SignedMaurerDistanceMap(
        gt_mask_aligned, insideIsPositive=False, 
        squaredDistance=False, useImageSpacing=True
    )
    pred_dist_map = sitk.SignedMaurerDistanceMap(
        pred_mask_itk, insideIsPositive=False, 
        squaredDistance=False, useImageSpacing=True
    )
    
    # 5. Get the distance values
    # Get the (x,y,z) coordinates of all surface points
    pred_surface_arr = sitk.GetArrayFromImage(pred_surface)
    gt_surface_arr = sitk.GetArrayFromImage(gt_surface)
    
    # Get the distance maps as arrays
    pred_dist_map_arr = sitk.GetArrayFromImage(pred_dist_map)
    gt_dist_map_arr = sitk.GetArrayFromImage(gt_dist_map)

    # 6. Sample the distances
    # Find all distances from the GT map at the Pred surface locations
    distances_pred_to_gt = np.abs(gt_dist_map_arr[pred_surface_arr > 0])
    
    # Find all distances from the Pred map at the GT surface locations
    distances_gt_to_pred = np.abs(pred_dist_map_arr[gt_surface_arr > 0])
    
    # 7. Concatenate all surface distances
    all_surface_distances = np.concatenate((distances_pred_to_gt, distances_gt_to_pred))
    
    if len(all_surface_distances) == 0:
        # This happens if one or both masks are empty
        print("Warning: No surfaces found. Returning 0.")
        return 0.0

    # 8. Calculate and return the 95th percentile
    hausdorff_95 = np.percentile(all_surface_distances, 95)
    
    return hausdorff_95

def calculate_mean_surface_distance(predicted_mask_path, ground_truth_mask_path):
    """
    Loads, aligns, and computes the Mean Average Surface Distance (MASD).
    
    This metric is the average of all distances from the surface of
    mask A to the closest point on mask B, and vice-versa.
    """
    
    # 1. Load masks
    pred_mask_itk = sitk.ReadImage(str(predicted_mask_path), sitk.sitkUInt8)
    gt_mask_itk = sitk.ReadImage(str(ground_truth_mask_path), sitk.sitkUInt8)
    
    # 2. Align ground truth to the predicted mask's grid
    gt_mask_aligned = sitk.Resample(
        gt_mask_itk, pred_mask_itk, sitk.Transform(),
        sitk.sitkNearestNeighbor, 0.0, gt_mask_itk.GetPixelID()
    )
    
    # 3. Get the surface (contour) of each 3D mask
    pred_surface = sitk.BinaryContour(pred_mask_itk, backgroundValue=0)
    gt_surface = sitk.BinaryContour(gt_mask_aligned, backgroundValue=0)
    
    # 4. Get the distance maps
    gt_dist_map = sitk.SignedMaurerDistanceMap(
        gt_mask_aligned, insideIsPositive=False, 
        squaredDistance=False, useImageSpacing=True
    )
    pred_dist_map = sitk.SignedMaurerDistanceMap(
        pred_mask_itk, insideIsPositive=False, 
        squaredDistance=False, useImageSpacing=True
    )
    
    # 5. Get the distance values
    pred_surface_arr = sitk.GetArrayFromImage(pred_surface)
    gt_surface_arr = sitk.GetArrayFromImage(gt_surface)
    pred_dist_map_arr = sitk.GetArrayFromImage(pred_dist_map)
    gt_dist_map_arr = sitk.GetArrayFromImage(gt_dist_map)

    # 6. Sample the distances
    distances_pred_to_gt = np.abs(gt_dist_map_arr[pred_surface_arr > 0])
    distances_gt_to_pred = np.abs(pred_dist_map_arr[gt_surface_arr > 0])
    
    # 7. Concatenate all surface distances
    all_surface_distances = np.concatenate((distances_pred_to_gt, distances_gt_to_pred))
    
    if len(all_surface_distances) == 0:
        print("Warning: No surfaces found. Returning 0.")
        return 0.0

    # 8. Calculate and return the mean
    mean_surface_distance = np.mean(all_surface_distances)
    
    return mean_surface_distance

def calculate_mean_2d_com_error(predicted_mask_path, 
                                ground_truth_mask_path, 
                                original_video_path):
    """
    Calculates the mean 2D center-of-mass error in mm, averaged over all frames.
    
    This function needs the original video path to get the correct 
    physical (x, y) spacing.
    """
    
    # 1. Load masks
    pred_mask_itk = sitk.ReadImage(str(predicted_mask_path))
    gt_mask_itk = sitk.ReadImage(str(ground_truth_mask_path))
    
    # 2. Align ground truth to the predicted mask's grid
    gt_mask_aligned = sitk.Resample(
        gt_mask_itk, pred_mask_itk, sitk.Transform(),
        sitk.sitkNearestNeighbor, 0.0, gt_mask_itk.GetPixelID()
    )
    
    # 3. Get correct physical spacing (in mm) from the *original video*
    video_itk = sitk.ReadImage(str(original_video_path))
    # GetSpacing() returns (sp_t, sp_h, sp_w)
    original_spacing = video_itk.GetSpacing()
    spacing_h = original_spacing[1]
    spacing_w = original_spacing[2]
    
    # 4. Get arrays. Our saved masks are (w, h, t)
    pred_arr = sitk.GetArrayFromImage(pred_mask_itk)
    gt_arr = sitk.GetArrayFromImage(gt_mask_aligned)
    
    num_frames = pred_arr.shape[2]
    frame_distances = []
    
    # 5. Loop over every frame (2D slice)
    for t in range(num_frames):
        pred_slice = pred_arr[:, :, t]
        gt_slice = gt_arr[:, :, t]
        
        # Check if both masks exist in this frame
        if np.sum(pred_slice) > 0 and np.sum(gt_slice) > 0:
            
            # Get center of mass (w_coord, h_coord)
            com_pred = center_of_mass(pred_slice)
            com_gt = center_of_mass(gt_slice)
            
            # Calculate distance in mm
            delta_w_mm = (com_pred[0] - com_gt[0]) * spacing_w
            delta_h_mm = (com_pred[1] - com_gt[1]) * spacing_h
            
            dist_mm = np.sqrt(delta_w_mm**2 + delta_h_mm**2)
            frame_distances.append(dist_mm)
            
    if not frame_distances:
        # No frames had both a pred and gt mask
        print("Warning: No matching frames found. Returning 0.")
        return 0.0
    
    # 6. Return the mean of all frame distances
    return np.mean(frame_distances)

def benchmark_inference_speed(model, video_tensor, query_tensor):
    """
    Benchmarks the CoTracker inference speed (in seconds and FPS).
    Includes a warm-up run to ensure accurate CUDA timing.
    """
    
    # 1. Warm-up run
    # This loads all CUDA kernels so the *real* test isn't slowed down
    print("Running GPU warm-up...")
    with torch.no_grad():
        _ = model(video_tensor, queries=query_tensor)
    
    # Ensure all GPU operations are finished before starting timer
    torch.cuda.synchronize()
    
    # 2. Real benchmark
    print("Running benchmark...")
    start_time = time.time()
    
    with torch.no_grad():
        # This is the line that runs the tracking
        pred_tracks, pred_visibility = model(video_tensor, queries=query_tensor)
        
    # Wait for the GPU to finish the job before stopping the timer
    torch.cuda.synchronize()
    
    end_time = time.time()
    
    # 3. Calculate results
    inference_time = end_time - start_time
    num_frames = video_tensor.shape[1] # Get frame count (e.g., 100)
    fps = num_frames / inference_time
    
    return inference_time, fps



# --- 7. Main execution ---
if __name__ == "__main__":
    
    # --- 1. DEFINE ROOT PATHS ---
    ROOT_DATA_DIR = Path('/nfs/asmfsnobackup1/asmnobackup/user/roethl_i/TrackRAD2025/trackrad2025_labeled_training_data')
    ROOT_RESULTS_DIR = Path('/nfs/asmfsnobackup1/asmnobackup/user/roethl_i/TrackRAD2025/results')
    CHECKPOINT_PATH = './checkpoints/cotracker_stride_4_wind_8.pth'
    
    # --- 2. PREPARE RESULTS FILE ---
    # Create a single CSV file for all results
    csv_filename = ROOT_RESULTS_DIR / "benchmark_results.csv"
    csv_header = [
        "Case_ID", 
        "Dice_Score", 
        "HD95_mm", 
        "MASD_mm", 
        "CoM_Error_mm", 
        "Inference_Time_s", 
        "FPS",
        "Status"
    ]
    
    # Write the header row
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
    
    # --- 3. LOAD MODEL ONCE ---
    print(f"Loading model from {CHECKPOINT_PATH}...")
    model = CoTrackerPredictor(checkpoint=CHECKPOINT_PATH).cuda().eval()
    
    # --- 4. FIND AND PROCESS ALL CASES ---
    case_dirs = [d for d in ROOT_DATA_DIR.iterdir() if d.is_dir()]
    print(f"Found {len(case_dirs)} potential cases. Starting processing...")
    
    for case_dir in case_dirs:
        case_id = case_dir.name
        print(f"\n--- Processing Case: {case_id} ---")
        
        results_row = {"Case_ID": case_id}
        
        try:
            # --- 5. DEFINE FILE PATHS FOR THIS CASE ---
            video_path = case_dir / "images" / f"{case_id}_frames.mha"
            gt_label_path = case_dir / "targets" / f"{case_id}_first_label.mha"
            gt_mask_path = case_dir / "targets" / f"{case_id}_labels.mha"
            
            output_dir = ROOT_RESULTS_DIR / case_id
            output_dir.mkdir(parents=True, exist_ok=True)
            pred_mask_path = output_dir / f"{case_id}_tracked_mask.mha"

            # Check if files exist
            if not video_path.exists():
                raise FileNotFoundError(f"Video file not found: {video_path}")
            if not gt_label_path.exists():
                raise FileNotFoundError(f"First label file not found: {gt_label_path}")
            if not gt_mask_path.exists():
                raise FileNotFoundError(f"Ground truth mask file not found: {gt_mask_path}")
            
            # --- 6. RUN THE TRACKING PIPELINE ---
            video_tensor = load_data_mha(video_path).cuda()
            contour_points, frame_idx = load_and_align_label(video_path, gt_label_path)
            queries_tensor = prepare_queries(contour_points, frame_idx, num_points=100)
            video_norm_gpu = normalize_video_for_model(video_tensor)

            # --- 7. RUN ALL BENCHMARKS ---
            
            # A) Speed Benchmark
            print("Running speed benchmark...")
            inf_time, fps = benchmark_inference_speed(model, video_norm_gpu, queries_tensor)
            results_row["Inference_Time_s"] = f"{inf_time:.4f}"
            results_row["FPS"] = f"{fps:.2f}"
            
            # (Run the model *again* without timing, just to get tracks for saving)
            with torch.no_grad():
                pred_tracks, _ = model(video_norm_gpu, queries=queries_tensor)
            pred_tracks_np = pred_tracks.cpu().numpy().squeeze()
            
            # B) Save the predicted mask
            save_tracked_mask_mha(pred_tracks_np, video_path, pred_mask_path)
            
            # C) Geometric Benchmarks (Dice, HD95, etc.)
            print("Running geometric benchmarks...")
            dice = calculate_dice_score(pred_mask_path, gt_mask_path)
            hd95 = calculate_95_hausdorff(pred_mask_path, gt_mask_path)
            masd = calculate_mean_surface_distance(pred_mask_path, gt_mask_path)
            com_error = calculate_mean_2d_com_error(pred_mask_path, gt_mask_path, video_path)
            
            results_row["Dice_Score"] = f"{dice:.4f}"
            results_row["HD95_mm"] = f"{hd95:.4f}"
            results_row["MASD_mm"] = f"{masd:.4f}"
            results_row["CoM_Error_mm"] = f"{com_error:.4f}"
            
            results_row["Status"] = "Success"
            print(f"--- Successfully completed Case: {case_id} ---")

        except Exception as e:
            # Log failure
            print(f"!!! FAILED Case: {case_id} with error: {e}")
            results_row["Status"] = f"Failed: {e}"
        
        # --- 8. SAVE RESULTS FOR THIS CASE ---
        # Append this case's results to the CSV
        with open(csv_filename, 'a', newline='') as f:
            writer = csv.writer(f)
            # Write in the same order as the header
            writer.writerow([results_row.get(h, "N/A") for h in csv_header])

    print(f"\nBatch processing finished. Results saved to {csv_filename}")

'''
# --- 7. Main execution ---
if __name__ == "__main__":
    
    # --- 1. DEFINE ROOT PATHS ---
    ROOT_DATA_DIR = Path('/nfs/asmfsnobackup1/asmnobackup/user/roethl_i/TrackRAD2025/trackrad2025_labeled_training_data')
    ROOT_RESULTS_DIR = Path('/nfs/asmfsnobackup1/asmnobackup/user/roethl_i/TrackRAD2025/results')
    CHECKPOINT_PATH = './checkpoints/cotracker_stride_4_wind_8.pth'
    
    # --- 2. LOAD MODEL ONCE ---
    print(f"Loading model from {CHECKPOINT_PATH}...")
    model = CoTrackerPredictor(checkpoint=CHECKPOINT_PATH).cuda().eval()
    
    # --- 3. FIND AND PROCESS ALL CASES ---
    # Get all subdirectories in the root data folder
    case_dirs = [d for d in ROOT_DATA_DIR.iterdir() if d.is_dir()]
    
    if not case_dirs:
        print(f"Error: No subdirectories found in {ROOT_DATA_DIR}")
    
    print(f"Found {len(case_dirs)} potential cases. Starting processing...")
    
    for case_dir in case_dirs:
        case_id = case_dir.name # e.g., "A_001"
        print(f"\n--- Processing Case: {case_id} ---")
        
        try:
            # --- 4. DEFINE FILE PATHS FOR THIS CASE ---
            video_path = case_dir / "images" / f"{case_id}_frames.mha"
            label_path = case_dir / "targets" / f"{case_id}_first_label.mha"
            
            # Define output directory and file
            output_dir = ROOT_RESULTS_DIR / case_id
            output_dir.mkdir(parents=True, exist_ok=True)
            output_mask_path = output_dir / f"{case_id}_tracked_mask.mha"

            # --- 5. CHECK IF FILES EXIST ---
            if not video_path.exists():
                print(f"Skipping: Video file not found at {video_path}")
                continue
            if not label_path.exists():
                print(f"Skipping: Label file not found at {label_path}")
                continue
            
            # --- 6. RUN THE FULL PIPELINE ---
            
            # 1. Load video
            video_tensor = load_data_mha(video_path).cuda()
            
            # 2. Load and align label
            contour_points, frame_idx = load_and_align_label(video_path, label_path)
            
            # 3. Prepare queries
            queries_tensor = prepare_queries(contour_points, frame_idx, num_points=100)
            
            # 4. Normalize video for model
            video_norm_gpu = normalize_video_for_model(video_tensor)
            
            # 5. Run tracker (model is already loaded)
            print(f"Running CoTracker on {case_id}...")
            with torch.no_grad():
                pred_tracks, _ = model(video_norm_gpu, queries=queries_tensor) 
            
            pred_tracks_np = pred_tracks.cpu().numpy().squeeze()
            print("Tracking complete.")
            
            # 6. Save the final mask
            save_tracked_mask_mha(pred_tracks_np, video_path, output_mask_path)
            
            print(f"--- Successfully completed Case: {case_id} ---")

        except Exception as e:
            # If one case fails, log it and continue with the next
            print(f"!!! FAILED Case: {case_id} with error: {e}")
            pass

    print("\nBatch processing finished.")
    '''