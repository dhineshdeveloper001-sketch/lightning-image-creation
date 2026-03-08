import os
import csv
import io
import json
import logging
import tempfile
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, request, render_template, jsonify, send_file
import torch
import lpips
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'super_secret_antigravity_key'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')

# ── Directories ───────────────────────────────────────────────────────────────
TARGET_FOLDER = Path("./project/targets")
SUBMISSION_FOLDER = Path("./project/uploads")

TARGET_FOLDER.mkdir(exist_ok=True, parents=True)
SUBMISSION_FOLDER.mkdir(exist_ok=True, parents=True)

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ── Core Image Scoring System (LPIPS Multi-Target) ────────────────────────────
class EventScoringSystem:
    def __init__(self):
        # Automatic Hardware Acceleration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging.info(f"Initializing LPIPS (AlexNet) on device: {self.device}")

        self.loss_fn = lpips.LPIPS(net='alex').to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.target_tensors = {}
        self.load_targets()

    def load_targets(self):
        for img_path in TARGET_FOLDER.glob("*.*"):
            if img_path.suffix.lower() in set(['.jpg', '.jpeg', '.png', '.webp']):
                try:
                    target_name = img_path.stem.lower()
                    img = Image.open(img_path).convert("RGB")
                    tensor = self.transform(img).unsqueeze(0)
                    self.target_tensors[target_name] = tensor.to(self.device)
                except Exception as e:
                    logging.error(f"Failed to load target {img_path.name}: {e}")
        logging.info(f"Loaded {len(self.target_tensors)} target images.")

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

    def calculate_distance(self, target_tensor: torch.Tensor, generated_path: Path) -> float:
        """Calculates distance against a pre-loaded target tensor."""
        try:
            img_generated = self.load_and_transform(generated_path)

            with torch.no_grad():
                distance = self.loss_fn(target_tensor, img_generated)

            return distance.item()
        except Exception as e:
            logging.error(f"Failed to process {generated_path.name}: {e}")
            return float('inf')

    def calculate_score(self, submission_path: Path, target_name: str) -> float:
        if not self.target_tensors:
            self.load_targets()
            
        target_tensor = self.target_tensors.get(target_name.lower())
        if target_tensor is None:
            logging.warning(f"Target '{target_name}' not matched.")
            raise ValueError(f"Not Matched (Invalid Target: {target_name})")
                
        distance = self.calculate_distance(target_tensor, submission_path)
        
        D_MAX = 0.65
        if distance == float('inf'):
            similarity_score = 0.0
        else:
            ratio = min(distance / D_MAX, 1.0)
            similarity_score = (1.0 - (ratio ** 2)) * 100

        return round(similarity_score, 2)

logging.info("Loading LPIPS scorer...")
_scorer = EventScoringSystem()

# ── Global State (Old UI style) ───────────────────────────────────────────────
global_results: dict = {}
results_lock = threading.Lock()

def make_key(participant: str, college: str) -> str:
    return f"{participant.strip().lower()}_{college.strip().lower()}"

def recompute_final(all_subs: list) -> list:
    """Takes the top 2 highest scoring unique targets for a participant."""
    best_per_target = {}
    for sub in all_subs:
        t = sub['Target']
        if t not in best_per_target or sub['Score'] > best_per_target[t]['Score']:
            best_per_target[t] = sub
    
    top2 = sorted(best_per_target.values(), key=lambda x: x['Score'], reverse=True)[:2]
    return top2

def score_file(file_obj, target: str) -> float | str:
    if not allowed_file(file_obj.filename): return "Invalid file type"
    ext = file_obj.filename.rsplit('.', 1)[-1]
    fd, tmp = tempfile.mkstemp(suffix='.' + ext)
    try:
        with os.fdopen(fd, 'wb') as f:
            file_obj.save(f)
        return _scorer.calculate_score(Path(tmp), target)
    except ValueError as ve:
        return str(ve)
    except Exception as e:
        logging.error(f"score_file error: {e}")
        return "Scoring failed"
    finally:
        if os.path.exists(tmp): os.remove(tmp)

def build_entry(p_key: str, data: dict, rank: int) -> dict:
    top2 = data.get('Top2', [])
    return {
        'rank':        rank,
        'key':         p_key,
        'participant': data['Participant'],
        'college':     data['College'],
        'photo1Score': top2[0]['Score']  if len(top2) > 0 else 0.0,
        'target1':     top2[0]['Target'] if len(top2) > 0 else '-',
        'photo2Score': top2[1]['Score']  if len(top2) > 1 else 0.0,
        'target2':     top2[1]['Target'] if len(top2) > 1 else '-',
        'finalScore':  data['Final Score'],
        'timestamp':   data['Timestamp'],
    }

def sorted_leaderboard():
    return sorted(global_results.items(), key=lambda kv: kv[1]['Final Score'], reverse=True)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/bulk_process', methods=['POST'])
def bulk_process():
    participant_raw = request.form.get('participantName', '').strip()
    college_raw     = request.form.get('collegeName', '').strip()
    target_raw      = request.form.get('target', '').strip().lower()

    if not participant_raw or not college_raw or not target_raw:
        return jsonify({'success': False, 'error': 'Missing Participant, College, or Target Name'}), 400

    file = request.files.get('image')
    if not file or not file.filename:
        return jsonify({'success': False, 'error': 'No image provided'}), 400

    score = score_file(file, target_raw)
    if isinstance(score, str):
        return jsonify({'success': False, 'error': score}), 400
    if score is None:
        return jsonify({'success': False, 'error': 'Could not compute score'}), 500

    p_key = make_key(participant_raw, college_raw)
    is_new = False
    
    with results_lock:
        if p_key not in global_results:
            is_new = True
            global_results[p_key] = {
                'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'Participant': participant_raw,
                'College': college_raw,
                'AllSubmissions': [],
                'Top2': [],
                'Final Score': 0.0,
            }
        rec = global_results[p_key]
        rec['AllSubmissions'].append({'Target': target_raw, 'Score': score})
        
        # Anti-gravity logic: average of top 2
        rec['Top2'] = recompute_final(rec['AllSubmissions'])
        if len(rec['Top2']) == 2:
            rec['Final Score'] = round((rec['Top2'][0]['Score'] + rec['Top2'][1]['Score']) / 2.0, 2)
        elif len(rec['Top2']) == 1:
            rec['Final Score'] = rec['Top2'][0]['Score']
        
        rec['Timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        lb = sorted_leaderboard()
        rank = next((i + 1 for i, (k, _) in enumerate(lb) if k == p_key), 1)
        entry = build_entry(p_key, rec, rank)

    return jsonify({
        'success': True,
        'isNewParticipant': is_new,
        'score': score,
        'target': target_raw,
        'entry': entry,
    })

@app.route('/process_manual', methods=['POST'])
def process_manual():
    participant = request.form.get('participant', '').strip()
    college     = request.form.get('college', '').strip()
    t1          = request.form.get('target1', '').strip().lower()
    t2          = request.form.get('target2', '').strip().lower()
    
    if not participant or not college:
        return jsonify({'success': False, 'error': 'Participant and College required'}), 400

    p_key = make_key(participant, college)
    is_new = False

    with results_lock:
        if p_key not in global_results:
            is_new = True
            global_results[p_key] = {
                'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'Participant': participant,
                'College': college,
                'AllSubmissions': [],
                'Top2': [],
                'Final Score': 0.0,
            }
        rec = global_results[p_key]

        f1 = request.files.get('photo1')
        f2 = request.files.get('photo2')
        
        if f1 and f1.filename and t1:
            s1 = score_file(f1, t1)
            if isinstance(s1, str):
                return jsonify({'success': False, 'error': f"Photo 1: {s1}"}), 400
            elif s1 is not None:
                rec['AllSubmissions'].append({'Target': t1, 'Score': s1})
                
        if f2 and f2.filename and t2:
            s2 = score_file(f2, t2)
            if isinstance(s2, str):
                return jsonify({'success': False, 'error': f"Photo 2: {s2}"}), 400
            elif s2 is not None:
                rec['AllSubmissions'].append({'Target': t2, 'Score': s2})

        rec['Top2'] = recompute_final(rec['AllSubmissions'])
        if len(rec['Top2']) == 2:
            rec['Final Score'] = round((rec['Top2'][0]['Score'] + rec['Top2'][1]['Score']) / 2.0, 2)
        elif len(rec['Top2']) == 1:
            rec['Final Score'] = rec['Top2'][0]['Score']
            
        rec['Timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        lb = sorted_leaderboard()
        rank = next((i + 1 for i, (k, _) in enumerate(lb) if k == p_key), 1)
        entry = build_entry(p_key, rec, rank)

    return jsonify({'success': True, 'isNewParticipant': is_new, 'entry': entry})

@app.route('/leaderboard', methods=['GET'])
def leaderboard():
    with results_lock:
        lb = sorted_leaderboard()
        entries = [build_entry(k, v, i + 1) for i, (k, v) in enumerate(lb)]
    return jsonify({'success': True, 'leaderboard': entries})

@app.route('/stats', methods=['GET'])
def stats():
    with results_lock:
        participants = len(global_results)
        total = sum(len(v['AllSubmissions']) for v in global_results.values())
    return jsonify({'success': True, 'participantsCount': participants, 'totalImages': total})

@app.route('/download_csv', methods=['GET'])
def download_csv():
    si = io.StringIO()
    writer = csv.writer(si)
    writer.writerow(['Rank', 'Participant', 'College', 'Photo1 Score', 'Target1', 'Photo2 Score', 'Target2', 'Final Score'])
    with results_lock:
        lb = sorted_leaderboard()
        for i, (k, data) in enumerate(lb, start=1):
            top2 = data.get('Top2', [])
            s1 = top2[0]['Score'] if len(top2) > 0 else 0.0
            t1 = top2[0]['Target'] if len(top2) > 0 else '-'
            s2 = top2[1]['Score'] if len(top2) > 1 else 0.0
            t2 = top2[1]['Target'] if len(top2) > 1 else '-'
            writer.writerow([i, data['Participant'], data['College'], s1, t1, s2, t2, data['Final Score']])

    out = io.BytesIO()
    out.write(si.getvalue().encode('utf-8'))
    out.seek(0)
    return send_file(out, mimetype='text/csv', download_name='symposium_leaderboard.csv', as_attachment=True)

@app.route('/clear_results', methods=['POST'])
def clear_results():
    with results_lock:
        global_results.clear()
        _scorer.load_targets() # refresh targets on clear
    return jsonify({'success': True})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
