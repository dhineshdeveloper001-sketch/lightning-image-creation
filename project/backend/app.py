"""
AI Image Recreation Competition - Backend
=========================================
Implements an image-to-image similarity scoring system using OpenAI's CLIP model.
Participants recreate predefined targets (target1-target5) and upload their images.
The system calculates cosine similarity, scales it to a percentage (0-100),
and maintains a live leaderboard.
"""

import os
import io
import csv
from pathlib import Path
from datetime import datetime

from flask import Flask, request, jsonify, send_file
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from transformers import CLIPProcessor, CLIPModel

# ─── Configuration ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
TARGETS_DIR = BASE_DIR / "targets"
UPLOADS_DIR = BASE_DIR / "uploads"

# Ensure directories exist
TARGETS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB limit

# ─── Global State & CLIP Model ──────────────────────────────────
# Store participant data in memory:
# { "participant_name": { "target1": 85.50, "target3": 92.20 } }
leaderboard_data = {}

# Preloaded target embeddings
target_embeddings = {}

# CLIP model resources
device = None
model = None
processor = None

def _to_tensor(output) -> torch.Tensor:
    """Extract tensor from transformers 4.x or 5.x CLIP output."""
    if isinstance(output, torch.Tensor):
        return output
    for attr in ('image_embeds', 'text_embeds', 'pooler_output'):
        if hasattr(output, attr):
            val = getattr(output, attr)
            if isinstance(val, torch.Tensor):
                return val
    raise ValueError(f"Cannot extract tensor from CLIP output: {type(output)}")

def embed_image(image_path: Path) -> torch.Tensor:
    """Load image from path and return L2-normalized CLIP embedding."""
    try:
        img = Image.open(image_path).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"Invalid image format: {e}")

    inputs = processor(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.get_image_features(**inputs)
        
    return F.normalize(_to_tensor(out), dim=-1).squeeze(0)  # (512,)

def load_clip_model():
    """Load the CLIP model and pre-embed the 5 target images."""
    global device, model, processor, target_embeddings
    
    print("[INFO] Loading CLIP model (openai/clip-vit-base-patch32)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "openai/clip-vit-base-patch32"
    
    model = CLIPModel.from_pretrained(model_id).to(device)
    processor = CLIPProcessor.from_pretrained(model_id)
    model.eval()
    print(f"[INFO] CLIP Model loaded on {device}.")

    # Preload and embed targets
    for i in range(1, 6):
        target_name = f"target{i}"
        target_path = TARGETS_DIR / f"{target_name}.jpg"
        
        # Touch a dummy file if it doesn't exist just to prevent crashes during init,
        # but in a real scenario, the host should place target1.jpg - target5.jpg here.
        if target_path.exists():
            try:
                target_embeddings[target_name] = embed_image(target_path)
                print(f"[INFO] Loaded and embedded {target_name}.jpg")
            except Exception as e:
                print(f"[ERROR] Failed to embed {target_name}.jpg: {e}")
        else:
            print(f"[WARN] Target image missing: {target_path}")

# Initialize model at startup
load_clip_model()


# ─── API Endpoints ─────────────────────────────────────────────

@app.route('/upload_image', methods=['POST'])
def upload_image():
    """
    Accepts:
        participant_name (str)
        target_id (str) e.g., 'target1'
        image (file)
    Returns: similarity score percentage.
    """
    participant = request.form.get('participant_name', '').strip()
    target_id = request.form.get('target_id', '').strip().lower()
    
    if not participant:
        return jsonify({"error": "participant_name is required"}), 400
    if not target_id or target_id not in [f"target{i}" for i in range(1, 6)]:
        return jsonify({"error": "Valid target_id is required (target1 to target5)"}), 400
        
    if target_id not in target_embeddings:
        return jsonify({"error": f"{target_id} is not configured on the server"}), 500

    file = request.files.get('image')
    if not file or not file.filename:
        return jsonify({"error": "No image file provided"}), 400

    # Save uploaded file
    ext = file.filename.rsplit('.', 1)[-1] if '.' in file.filename else 'jpg'
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    safe_name = f"{participant}_{target_id}_{timestamp}.{ext}"
    save_path = UPLOADS_DIR / safe_name
    
    try:
        file.save(save_path)
        
        # Calculate similarity
        user_emb = embed_image(save_path)
        target_emb = target_embeddings[target_id]
        
        # Cosine similarity using dot product since they are L2-normalized
        sim = torch.dot(user_emb, target_emb).item()
        
        # Formula: (similarity + 1) / 2 * 100
        score = round(((sim + 1) / 2) * 100, 2)
        
        # Update leaderboard
        if participant not in leaderboard_data:
            leaderboard_data[participant] = {}
            
        # Store score mapping participant -> target -> max_score
        current_max = leaderboard_data[participant].get(target_id, 0.0)
        if score > current_max:
            leaderboard_data[participant][target_id] = score
            
        return jsonify({
            "success": True, 
            "participant": participant,
            "target_id": target_id,
            "score": score
        })
        
    except Exception as e:
        return jsonify({"error": f"Failed to process image: {str(e)}"}), 500


@app.route('/leaderboard', methods=['GET'])
def leaderboard():
    """Returns the sorted leaderboard."""
    results = []
    
    for participant, scores_dict in leaderboard_data.items():
        # A participant may upload multiple images to different targets.
        # Rule: Keep the best 2 scores per participant.
        all_scores = list(scores_dict.values())
        all_scores.sort(reverse=True)
        top_2_scores = all_scores[:2]
        
        final_score = round(sum(top_2_scores), 2)
        
        results.append({
            "participant": participant,
            "top_2_scores": top_2_scores,
            "final_score": final_score
        })
    
    # Sort descending by final score
    results.sort(key=lambda x: x['final_score'], reverse=True)
    
    # Add rank
    for idx, r in enumerate(results):
        r['rank'] = idx + 1
        
    return jsonify({
        "success": True,
        "leaderboard": results
    })


@app.route('/stats', methods=['GET'])
def stats():
    """Returns total participants and images."""
    participants_count = len(leaderboard_data)
    total_images_scored = sum(len(scores) for scores in leaderboard_data.values())
    
    return jsonify({
        "success": True,
        "total_participants": participants_count,
        "total_images_processed": total_images_scored
    })


@app.route('/clear_results', methods=['POST'])
def clear_results():
    """Resets the competition."""
    leaderboard_data.clear()
    
    # Optionally wipe uploads directory
    for f in UPLOADS_DIR.glob('*'):
        try:
            f.unlink()
        except OSError:
            pass
            
    return jsonify({"success": True, "message": "Competition results cleared"})


@app.route('/download_csv', methods=['GET'])
def download_csv():
    """Exports leaderboard to CSV."""
    si = io.StringIO()
    writer = csv.writer(si)
    writer.writerow(['Rank', 'Participant', 'Best Score 1', 'Best Score 2', 'Final Score (Sum)'])
    
    # Generate same sorted data
    lb_response = leaderboard().get_json()['leaderboard']
    
    for row in lb_response:
        s1 = row['top_2_scores'][0] if len(row['top_2_scores']) > 0 else 0.0
        s2 = row['top_2_scores'][1] if len(row['top_2_scores']) > 1 else 0.0
        
        writer.writerow([
            row['rank'], 
            row['participant'], 
            s1, 
            s2, 
            row['final_score']
        ])

    out = io.BytesIO()
    out.write(si.getvalue().encode('utf-8'))
    out.seek(0)
    
    return send_file(
        out, 
        mimetype='text/csv', 
        download_name='image_recreation_leaderboard.csv', 
        as_attachment=True
    )


if __name__ == '__main__':
    # Optimization: Use threaded handling to serve multiple requests efficiently
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
