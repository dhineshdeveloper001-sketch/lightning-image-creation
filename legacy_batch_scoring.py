import csv
import json
import logging
import sys
from pathlib import Path

import torch
import lpips
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

# Configure Professional Logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%H:%M:%S'
)

class EventScoringSystem:
    def __init__(self, targets_dir: Path):
        # Automatic Hardware Acceleration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging.info(f"Initializing LPIPS (AlexNet) on device: {self.device}")

        # LPIPS model and frozen weights
        self.loss_fn = lpips.LPIPS(net='alex').to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        # Pre-load all 5 target images into GPU memory for maximum performance
        self.targets = {}
        valid_extensions = {'.png', '.jpg', '.jpeg', '.webp'}
        
        logging.info(f"Loading target images from: {targets_dir}")
        for ext in valid_extensions:
            for filepath in targets_dir.glob(f"*{ext}"):
                if filepath.stem.startswith("target"):
                    self.targets[filepath.name] = self.load_and_transform(filepath)
                    logging.info(f"Loaded target reference: {filepath.name}")
        
        if not self.targets:
            logging.error(f"No target images found in {targets_dir}. Needs target1.jpg - target5.jpg.")
            sys.exit(1)


    def load_and_transform(self, img_path: Path) -> torch.Tensor:
        """Loads, transforms, and moves the image tensor to the correct device."""
        if not img_path.exists():
            raise FileNotFoundError(f"Missing file: {img_path}")

        try:
            img = Image.open(img_path).convert('RGB')
        except (UnidentifiedImageError, OSError) as e:
            raise ValueError(f"Unreadable or incomplete image data: {img_path} - {e}")

        tensor = self.transform(img).unsqueeze(0)
        return tensor.to(self.device)


    def calculate_distance(self, target_tensor: torch.Tensor, generated_tensor: torch.Tensor) -> float:
        """Calculates distance between two pre-loaded tensors."""
        with torch.no_grad():
            distance = self.loss_fn(target_tensor, generated_tensor)
        return distance.item()


    def score_participant(self, participant_dir: Path) -> dict:
        """Scores all images for a single participant and returns the best 2 matches."""
        valid_extensions = {'.png', '.jpg', '.jpeg', '.webp'}
        images = [f for f in participant_dir.iterdir() if f.is_file() and f.suffix.lower() in valid_extensions]
        
        if not images:
            return None

        # To ensure the same target is not matched twice, we must find the optimal assignment.
        # We compute a score matrix: Score[image][target]
        
        all_matches = [] # List of tuples: (image_path, target_name, score)
        
        for img_path in images:
            try:
                gen_tensor = self.load_and_transform(img_path)
            except Exception as e:
                logging.error(f"Failed to load {img_path}: {e}")
                continue
                
            for target_name, target_tensor in self.targets.items():
                dist = self.calculate_distance(target_tensor, gen_tensor)
                
                # --- QUADRATIC PENALTY (CURVE) ---
                D_MAX = 0.65
                if dist == float('inf'):
                    score = 0.0
                else:
                    ratio = min(dist / D_MAX, 1.0) 
                    score = (1.0 - (ratio ** 2)) * 100
                    
                all_matches.append((img_path, target_name, score))

        # Sort all possible combinations by highest score
        all_matches.sort(key=lambda x: x[2], reverse=True)
        
        # Select best matches greedily ensuring no duplicate target is selected
        selected_matches = []
        used_targets = set()
        used_images = set()
        
        for img_path, target_name, score in all_matches:
            if target_name not in used_targets and img_path not in used_images:
                selected_matches.append({
                    "image": img_path.name,
                    "target": target_name,
                    "score": round(score, 2)
                })
                used_targets.add(target_name)
                used_images.add(img_path)
                
                if len(selected_matches) == 2:
                    break
        
        # Calculate Final Participant Score (Average of the best 2)
        if not selected_matches:
            return None
            
        score1 = selected_matches[0]["score"] if len(selected_matches) > 0 else 0.0
        score2 = selected_matches[1]["score"] if len(selected_matches) > 1 else 0.0
        final_score = round((score1 + score2) / 2.0, 2) if len(selected_matches) == 2 else score1
        
        details = {
            "participant": participant_dir.name,
            "final_score": final_score,
            "image1_score": score1,
            "image1_target": selected_matches[0]["target"] if len(selected_matches) > 0 else None,
            "image2_score": score2,
            "image2_target": selected_matches[1]["target"] if len(selected_matches) > 1 else None,
        }
        
        return details


    def run_event_scoring(self, submissions_dir: Path) -> list:
        """Processes all participant folders and returns leaderboard."""
        if not submissions_dir.is_dir():
            logging.error(f"Submissions directory not found at {submissions_dir}. Aborting.")
            sys.exit(1)

        participant_folders = [d for d in submissions_dir.iterdir() if d.is_dir()]
        total_participants = len(participant_folders)

        if total_participants == 0:
            logging.warning("No participant folders found in the submissions directory.")
            return []

        logging.info(f"Found {total_participants} participants. Beginning batch scoring...")

        results = []
        for index, participant_dir in enumerate(participant_folders, 1):
            logging.info(f"Scoring [{index}/{total_participants}] Participant: {participant_dir.name}")
            data = self.score_participant(participant_dir)
            if data:
                results.append(data)

        # Sort by final average score descending
        results.sort(key=lambda x: x['final_score'], reverse=True)
        return results


def export_leaderboard(results: list, output_dir: Path, filename_suffix: str):
    """Generates clean JSON and CSV files."""
    if not results:
        logging.warning("No results to export.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"leaderboard_{filename_suffix}.csv"
    json_path = output_dir / f"leaderboard_{filename_suffix}.json"

    with open(csv_path, mode='w', newline='') as csv_file:
        fieldnames = ["Rank", "Participant", "Image1 Score", "Image2 Score", "Final Score"]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        
        for rank, row in enumerate(results, 1):
            writer.writerow({
                "Rank": rank,
                "Participant": row["participant"],
                "Image1 Score": f"{row['image1_score']}% ({row['image1_target']})",
                "Image2 Score": f"{row['image2_score']}% ({row['image2_target']})" if row['image2_target'] else "N/A",
                "Final Score": f"{row['final_score']}%"
            })

    ranked_json = [{"rank": i+1, **row} for i, row in enumerate(results)]
    with open(json_path, 'w') as json_file:
        json.dump(ranked_json, json_file, indent=4)

    logging.info(f"Leaderboard exported to {csv_path} and {json_path}")


if __name__ == "__main__":
    TARGETS_DIR = Path("./targets")
    SUBMISSIONS_DIR = Path("./submissions") 
    OUTPUT_DIR = Path("./results")

    # Creating dummy dirs for demonstration if they don't exist
    TARGETS_DIR.mkdir(exist_ok=True)
    SUBMISSIONS_DIR.mkdir(exist_ok=True)

    logging.info("--- Starting Multi-Target Multi-Participant Scoring ---")
    
    scorer = EventScoringSystem(targets_dir=TARGETS_DIR)
    final_rankings = scorer.run_event_scoring(submissions_dir=SUBMISSIONS_DIR)

    export_leaderboard(final_rankings, OUTPUT_DIR, "final")
    logging.info("--- Scoring Complete ---")
