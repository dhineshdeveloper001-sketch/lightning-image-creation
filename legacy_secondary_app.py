from flask import Flask, request, render_template, redirect, url_for, flash
import os
from pathlib import Path
from werkzeug.utils import secure_filename

from main_curve import EventScoringSystem

app = Flask(__name__)
app.secret_key = 'super_secret_key_for_flash_messages'
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200 MB total limit

TARGET_DIR = Path('uploads/target')
SUBMISSIONS_DIR = Path('uploads/submissions')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
TARGET_NAMES = ['flower', 'red', 'gray', 'darkark', 'dhinesh']

print("Loading model... this may take a moment.")
scorer = EventScoringSystem()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def clear_directory(directory: Path):
    if directory.exists():
        for item in directory.iterdir():
            if item.is_file():
                item.unlink()
    else:
        directory.mkdir(parents=True, exist_ok=True)

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', results=None, names=TARGET_NAMES)

@app.route('/compare', methods=['POST'])
def compare():
    clear_directory(TARGET_DIR)
    clear_directory(SUBMISSIONS_DIR)

    target_paths = {}
    for name in TARGET_NAMES:
        file_field = f'target_{name}'
        if file_field in request.files:
            target_file = request.files[file_field]
            if target_file and allowed_file(target_file.filename):
                filename = secure_filename(target_file.filename)
                target_path = TARGET_DIR / f"{name}_{filename}"
                target_file.save(str(target_path))
                target_paths[name] = target_path

    if len(target_paths) == 0:
        flash("Please upload at least one target image.", "error")
        return redirect(url_for('index'))

    submissions = request.files.getlist('submission_images')
    if not submissions or submissions[0].filename == '':
        flash("No submission images selected.", "error")
        return redirect(url_for('index'))

    valid_submissions = 0
    for sub_file in submissions:
        if sub_file and allowed_file(sub_file.filename):
            filename = secure_filename(sub_file.filename)
            sub_path = SUBMISSIONS_DIR / filename
            sub_file.save(str(sub_path))
            valid_submissions += 1
            
    if valid_submissions == 0:
        flash("No valid submission images found.", "error")
        return redirect(url_for('index'))

    try:
        results = []
        
        # Pre-load all available targets
        target_tensors = {}
        for name, path in target_paths.items():
            target_tensors[name] = scorer.load_and_transform(path)

        for file_path in SUBMISSIONS_DIR.iterdir():
            if file_path.is_file() and allowed_file(file_path.name):
                parts = file_path.name.split('_', 2)
                
                if len(parts) == 3:
                    name, college, orig_filename = parts
                else:
                    # If format is wrong, try to handle gracefully or skip
                    name, college, orig_filename = "unknown", "unknown", file_path.name

                # The strict target matching requirement:
                # Compare against the parsed `name` from the filename, but MUST exist in `target_tensors`.
                score_result = {
                    "raw_filename": file_path.name,
                    "name": name.capitalize(),
                    "college": college.upper(),
                    "filename": orig_filename,
                    "score": 0.0,
                    "status": "Target Missing/Not Matched"
                }

                if name in target_tensors:
                    target_tensor = target_tensors[name]
                    distance = scorer.calculate_distance(target_tensor, file_path)
                    
                    D_MAX = 0.65
                    if distance == float('inf'):
                        similarity_score = 0.0
                    else:
                        ratio = min(distance / D_MAX, 1.0)
                        similarity_score = (1.0 - (ratio ** 2)) * 100
                    
                    score_result["score"] = round(similarity_score, 2)
                    score_result["status"] = "Success"
                else:
                    # Explicit mismatch/missing rejection
                    score_result["status"] = f"Not Matched (Invalid Target: {name})"
                
                results.append(score_result)
        
        results.sort(key=lambda x: x['score'], reverse=True)
        return render_template('index.html', results=results, names=TARGET_NAMES)

    except Exception as e:
        flash(f"Error during comparison: {str(e)}", "error")
        return redirect(url_for('index'))

if __name__ == '__main__':
    clear_directory(TARGET_DIR)
    clear_directory(SUBMISSIONS_DIR)
    app.run(debug=True, port=5000)
