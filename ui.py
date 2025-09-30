from flask import Flask, request, jsonify, render_template, redirect, url_for
import os
from flask_bcrypt import Bcrypt
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from datetime import timedelta
import joblib
import numpy as np
import csv
from functools import lru_cache
from scipy.sparse import hstack
import json
import datetime

app = Flask(__name__)
app.config["JWT_SECRET_KEY"] = "super-secret-key"  # change in production
app.config["JWT_ACCESS_TOKEN_EXPIRES"] = timedelta(minutes=30)  # Token expiry (optional)

# ✅ Database config (SQLite files)
# Ensure instance directory exists and point DBs to absolute paths
INSTANCE_DIR = os.path.join(os.path.dirname(__file__), 'instance')
os.makedirs(INSTANCE_DIR, exist_ok=True)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(INSTANCE_DIR, 'users.db').replace('\\', '/')
app.config['SQLALCHEMY_BINDS'] = {
    'profile': 'sqlite:///' + os.path.join(INSTANCE_DIR, 'profile.db').replace('\\', '/')
}
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

bcrypt = Bcrypt(app)
jwt = JWTManager(app)
db = SQLAlchemy(app)

# Load ML models and artifacts
try:
    # Try loading from models/backend/artifacts directory first
    job_model = joblib.load("models/backend/artifacts/job_role_model.pkl")
    scaler = joblib.load("models/backend/artifacts/scaler.pkl")
    degree_encoder = joblib.load("models/backend/artifacts/degree_encoder.pkl")
    major_encoder = joblib.load("models/backend/artifacts/major_encoder.pkl")
    jobrole_encoder = joblib.load("models/backend/artifacts/jobrole_encoder.pkl")
    skills_vectorizer = joblib.load("models/backend/artifacts/skills_vectorizer.pkl")
    certs_vectorizer = joblib.load("models/backend/artifacts/certs_vectorizer.pkl")
    print("Successfully loaded ML model from models/backend/artifacts:", type(job_model))
except FileNotFoundError:
    try:
        # Try loading from current directory as fallback
        job_model = joblib.load("job_role_model.pkl")
        scaler = joblib.load("scaler.pkl")
        degree_encoder = joblib.load("degree_encoder.pkl")
        major_encoder = joblib.load("major_encoder.pkl")
        jobrole_encoder = joblib.load("jobrole_encoder.pkl")
        skills_vectorizer = joblib.load("skills_vectorizer.pkl")
        certs_vectorizer = joblib.load("certs_vectorizer.pkl")
        print("Successfully loaded ML model from current directory:", type(job_model))
    except FileNotFoundError:
        try:
            # Try loading from backend/artifacts directory as second fallback
            job_model = joblib.load("backend/artifacts/job_role_model.pkl")
            scaler = joblib.load("backend/artifacts/scaler.pkl")
            degree_encoder = joblib.load("backend/artifacts/degree_encoder.pkl")
            major_encoder = joblib.load("backend/artifacts/major_encoder.pkl")
            jobrole_encoder = joblib.load("backend/artifacts/jobrole_encoder.pkl")
            skills_vectorizer = joblib.load("backend/artifacts/skills_vectorizer.pkl")
            certs_vectorizer = joblib.load("backend/artifacts/certs_vectorizer.pkl")
            print("Successfully loaded ML model from backend/artifacts:", type(job_model))
        except FileNotFoundError:
            print("Warning: ML model files not found. Using fallback predictions.")
            job_model, scaler, degree_encoder, major_encoder, jobrole_encoder, skills_vectorizer, certs_vectorizer = None, None, None, None, None, None, None
except Exception as e:
    print("Error loading ML models:", e)
    job_model, scaler, degree_encoder, major_encoder, jobrole_encoder, skills_vectorizer, certs_vectorizer = None, None, None, None, None, None, None

# ---------- Dataset metadata (categories) ----------
DATASET_PATH = "Dataset.csv"

def _safe_split(items_str):
    if not items_str:
        return []
    return [x.strip() for x in items_str.split(',') if x.strip()]

@lru_cache(maxsize=1)
def get_dataset_meta():
    degree = set()
    major = set()
    employed = set()
    experience = set()
    skills = set()
    certifications = set()
    industry = set()
    try:
        with open(DATASET_PATH, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                degree.add((row.get('Degree') or '').strip())
                major.add((row.get('Major') or '').strip())
                employed.add((row.get('Employed') or '').strip())
                try:
                    experience.add(int(float(row.get('Experience') or '0')))
                except Exception:
                    pass
                for s in _safe_split(row.get('Skills')):
                    skills.add(s)
                cert = (row.get('Certifications') or '').strip()
                if cert and cert.lower() != 'none':
                    for c in _safe_split(cert):
                        certifications.add(c)
                industry.add((row.get('Industry Preference') or '').strip())
    except Exception:
        return {
            'degree': [], 'major': [], 'employed': [], 'experience': [],
            'skills': [], 'certifications': [], 'industry': []
        }
    return {
        'degree': sorted([x for x in degree if x]),
        'major': sorted([x for x in major if x]),
        'employed': sorted([x for x in employed if x]),
        'experience': sorted(list(experience)),
        'skills': sorted([x for x in skills if x]),
        'certifications': sorted([x for x in certifications if x]),
        'industry': sorted([x for x in industry if x])
    }

@lru_cache(maxsize=1)
def load_dataset_rows():
    rows = []
    try:
        with open(DATASET_PATH, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    rows.append({
                        'Degree': (row.get('Degree') or '').strip(),
                        'Major': (row.get('Major') or '').strip(),
                        'CGPA': float(row.get('CGPA') or 0),
                        'Employed': (row.get('Employed') or '').strip().lower(),
                        'Experience': int(float(row.get('Experience') or 0)),
                        'Skills': set(_safe_split(row.get('Skills'))),
                        'Certifications': set([c for c in _safe_split(row.get('Certifications')) if c.lower() != 'none']),
                        'Industry Preference': (row.get('Industry Preference') or '').strip(),
                        'Job Role': (row.get('Job Role') or '').strip()
                    })
                except Exception:
                    continue
    except Exception:
        return []
    return rows

def score_similarity(user_profile, row):
    score = 0.0
    # exact matches
    score += 2.0 if user_profile['Degree'].lower() == row['Degree'].lower() and user_profile['Degree'] else 0.0
    score += 2.0 if user_profile['Major'].lower() == row['Major'].lower() and user_profile['Major'] else 0.0
    score += 1.5 if (user_profile['Employed'] or '').lower() == (row['Employed'] or '').lower() and row['Employed'] else 0.0
    score += 1.0 if (user_profile['Industry Preference'] or '').lower() == (row['Industry Preference'] or '').lower() and row['Industry Preference'] else 0.0
    # numeric closeness
    score += max(0.0, 2.0 - abs((user_profile['CGPA'] or 0) - (row['CGPA'] or 0)) / 1.0)  # within ~2 CGPA
    score += max(0.0, 2.0 - abs((user_profile['Experience'] or 0) - (row['Experience'] or 0)) / 2.0)
    # skills overlap (Jaccard-like)
    user_sk = user_profile['Skills']
    if user_sk:
        # Handle both string and set inputs
        if isinstance(user_sk, str):
            user_skills_set = set([s.strip() for s in user_sk.split(',') if s.strip()])
        else:
            user_skills_set = user_sk  # Already a set
        inter = len(user_skills_set & row['Skills'])
        score += min(3.0, 0.7 * inter)
    return score

def predict_job_role_from_dataset(user_profile):
    rows = load_dataset_rows()
    if not rows:
        return None, 0, [], []
    scored = []
    for r in rows:
        s = score_similarity(user_profile, r)
        scored.append((s, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:10]
    if not top:
        return None, 0, [], []
    # majority vote among top by score
    counts = {}
    for s, r in top:
        jr = r['Job Role']
        counts[jr] = counts.get(jr, 0) + 1
    best_role = max(counts.items(), key=lambda x: x[1])[0] if counts else top[0][1]['Job Role']
    # confidence from normalized score
    max_s = top[0][0]
    min_s = top[-1][0]
    conf = 75
    if max_s > 0:
        conf = int(60 + 40 * ((max_s - min_s) / (max_s or 1)))
        conf = max(50, min(98, conf))
    # recommendations: common skills/certs for that role missing from user
    role_rows = [r for s, r in top if r['Job Role'] == best_role]
    common_skills = set()
    common_certs = set()
    for r in role_rows:
        common_skills |= r['Skills']
        common_certs |= r['Certifications']
    missing_skills = sorted([s for s in common_skills if s and s not in user_profile['Skills']])[:6]
    missing_certs = sorted([c for c in common_certs if c and c not in user_profile['Certifications']])[:4]
    return best_role, conf, missing_skills, missing_certs

def get_top_3_predictions_with_dataset(user_profile):
    """Get top 3 job role predictions using dataset-based similarity scoring"""
    print(f"DEBUG: Using dataset-based predictions for: {user_profile}")
    rows = load_dataset_rows()
    if not rows:
        print("DEBUG: No dataset rows found, using fallback")
        return get_fallback_predictions()
    
    # Convert user profile skills to set for proper comparison
    user_profile_copy = user_profile.copy()
    if user_profile_copy.get('Skills'):
        user_profile_copy['Skills'] = set([s.strip() for s in user_profile_copy['Skills'].split(',') if s.strip()])
    else:
        user_profile_copy['Skills'] = set()
    
    # Score all rows based on similarity
    scored = []
    for r in rows:
        s = score_similarity(user_profile_copy, r)
        scored.append((s, r))
    
    # Sort by score (highest first)
    scored.sort(key=lambda x: x[0], reverse=True)
    
    # Get top 20 for better variety
    top_candidates = scored[:20]
    if not top_candidates:
        return get_fallback_predictions()
    
    # Count job roles by frequency and score
    role_scores = {}
    for score, row in top_candidates:
        role = row['Job Role']
        if role not in role_scores:
            role_scores[role] = {'total_score': 0, 'count': 0}
        role_scores[role]['total_score'] += score
        role_scores[role]['count'] += 1
    
    # Calculate average score and frequency for each role
    role_rankings = []
    for role, data in role_scores.items():
        avg_score = data['total_score'] / data['count']
        frequency = data['count']
        # Combined score: 70% average score + 30% frequency
        combined_score = (avg_score * 0.7) + (frequency * 0.3)
        role_rankings.append((role, combined_score, avg_score, frequency))
    
    # Sort by combined score
    role_rankings.sort(key=lambda x: x[1], reverse=True)
    
    # Get top 3 unique roles
    top_3 = []
    seen_roles = set()
    for role, combined_score, avg_score, frequency in role_rankings:
        if role not in seen_roles and len(top_3) < 3:
            # Calculate confidence based on score and frequency with better scaling
            base_confidence = avg_score * 100
            frequency_bonus = frequency * 3
            confidence = min(88, max(65, int(base_confidence + frequency_bonus)))
            top_3.append({
                'role': role,
                'confidence': confidence,
                'score': round(avg_score, 2),
                'frequency': frequency
            })
            seen_roles.add(role)
    
    return top_3

def get_fallback_predictions():
    """Fallback predictions when dataset is not available"""
    return [
        {
            'role': 'Software Engineer',
            'confidence': 78,
            'score': 0.78,
            'frequency': 1
        },
        {
            'role': 'Data Scientist',
            'confidence': 68,
            'score': 0.68,
            'frequency': 1
        },
        {
            'role': 'Backend Developer',
            'confidence': 58,
            'score': 0.58,
            'frequency': 1
        }
    ]

def get_top_3_predictions(user_profile):
    """Get top 3 job role predictions with confidence scores using ML model"""
    print(f"DEBUG: Model status - job_model: {job_model is not None}, scaler: {scaler is not None}")
    print(f"DEBUG: User profile: {user_profile}")
    
    if not job_model or not scaler or not degree_encoder or not major_encoder or not jobrole_encoder or not skills_vectorizer or not certs_vectorizer:
        print("DEBUG: Using fallback predictions - some models are None")
        return get_fallback_predictions()
    
    try:
        # --- Skills TF-IDF ---
        skills_text = user_profile.get('Skills', '') or ''
        X_skills = skills_vectorizer.transform([skills_text])

        # --- Certifications TF-IDF ---
        certs_text = user_profile.get('Certifications', '') or ''
        X_certs = certs_vectorizer.transform([certs_text])

        # --- Categorical features encoding ---
        degree_text = user_profile.get('Degree', '') or ''
        major_text = user_profile.get('Major', '') or ''
        
        # Handle unknown categories by using the first category
        try:
            degree_encoded = degree_encoder.transform([degree_text])[0]
        except ValueError:
            degree_encoded = 0  # Use first category as default
            
        try:
            major_encoded = major_encoder.transform([major_text])[0]
        except ValueError:
            major_encoded = 0  # Use first category as default

        # --- Numeric features with safe conversion ---
        try:
            cgpa = float(user_profile.get("CGPA", 3.5) or 3.5)
        except ValueError:
            cgpa = 3.5  # Default CGPA
        
        # Parse experience properly (handle ranges like "0-2 years")
        exp_text = user_profile.get("Experience", "1.0")
        if isinstance(exp_text, str):
            if '-' in exp_text:
                # Extract first number from range like "0-2 years"
                exp_text = exp_text.split('-')[0].strip()
            try:
                experience = float(exp_text)
            except ValueError:
                experience = 1.0  # Default
        else:
            experience = float(exp_text)

        num_skills = len([s for s in (user_profile.get("Skills","") or "").split(",") if s.strip()])
        num_certs = len([c for c in (user_profile.get("Certifications","") or "").split(",") if c.strip()])

        # --- Interaction features ---
        cgpa_x_exp = cgpa * experience
        skills_x_certs = num_skills * num_certs

        # --- Scale only numeric features (scaler was trained on numeric features only) ---
        # Create numeric features array
        X_num = np.array([[cgpa, experience, num_skills, num_certs, cgpa_x_exp, skills_x_certs]])
        
        # Scale only numeric features
        X_num_scaled = scaler.transform(X_num)
        
        # Create categorical features array  
        X_categorical = np.array([[degree_encoded, major_encoded]])
        
        # Combine all features exactly like in training
        X = hstack([X_skills, X_certs, X_categorical, X_num_scaled])

        # --- Predict probabilities ---
        probs = job_model.predict_proba(X)[0]
        top_indices = np.argsort(probs)[::-1][:3]
        
        # Get job role names from label encoder
        job_role_names = jobrole_encoder.classes_
        top_roles = [job_role_names[idx] for idx in top_indices]
        top_scores = probs[top_indices]

        # Calculate confidence scores with better scaling
        top_3_scores = top_scores[:3]
        
        # Apply better confidence scaling - ensure minimum 60% for top prediction
        if len(top_3_scores) > 0:
            # Scale scores to be more realistic (60-90% range)
            max_score = max(top_3_scores)
            min_score = min(top_3_scores)
            
            if max_score > min_score:
                # Scale to 60-90% range
                scaled_scores = []
                for score in top_3_scores:
                    scaled = 60 + (30 * (score - min_score) / (max_score - min_score))
                    scaled_scores.append(scaled / 100)  # Convert to 0-1 range
            else:
                # If all scores are same, give reasonable distribution
                scaled_scores = [0.75, 0.65, 0.55][:len(top_3_scores)]
        else:
            scaled_scores = [0.75, 0.65, 0.55]
        
        # Normalize to sum to 1.0
        total_score = sum(scaled_scores)
        normalized_scores = [score / total_score for score in scaled_scores]
        
        predictions = []
        for i, (role, score) in enumerate(zip(top_roles[:3], normalized_scores)):
            confidence_pct = round(float(score) * 100, 1)
            
            # Add confidence level interpretation
            if confidence_pct >= 60:
                level = "High"
            elif confidence_pct >= 40:
                level = "Medium"
            else:
                level = "Low"
            
            predictions.append({
                "role": role, 
                "confidence": confidence_pct,
                "level": level,
                "rank": i + 1
            })

        print(f"DEBUG: ML predictions generated: {predictions}")
        return predictions
    except Exception as e:
        print("Error in ML prediction:", e)
        return get_fallback_predictions()

# ---------- Database Models ----------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    
    # Relationship to profile
    profile = db.relationship('UserProfile', backref='user', uselist=False, cascade='all, delete-orphan')

class UserProfile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    full_name = db.Column(db.String(200), nullable=True)
    email = db.Column(db.String(200), nullable=True)
    phone = db.Column(db.String(50), nullable=True)
    about = db.Column(db.Text, nullable=True)
    degree = db.Column(db.String(200), nullable=False)
    cgpa = db.Column(db.Float, nullable=False)
    major = db.Column(db.String(200), nullable=False)
    skills = db.Column(db.Text, nullable=False)  # Store as comma-separated string
    employed = db.Column(db.String(20), nullable=True)  # Yes/No
    experience = db.Column(db.Integer, nullable=True)
    certifications = db.Column(db.Text, nullable=True)
    industry_preference = db.Column(db.String(200), nullable=True)
    created_at = db.Column(db.DateTime, default=db.func.current_timestamp())
    updated_at = db.Column(db.DateTime, default=db.func.current_timestamp(), onupdate=db.func.current_timestamp())

class Prediction(db.Model):
    __bind_key__ = 'profile'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=False)
    username = db.Column(db.String(100), nullable=False)
    job_role = db.Column(db.String(200), nullable=False)
    confidence = db.Column(db.Integer, nullable=True)
    degree = db.Column(db.String(100), nullable=True)
    major = db.Column(db.String(100), nullable=True)
    cgpa = db.Column(db.Float, nullable=True)
    skills = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=db.func.current_timestamp())

# ---------- Routes ----------
@app.route("/")
def home():
    return redirect(url_for("login_page"))

@app.route("/login_page")
def login_page():
    return render_template("login_front.html")

@app.route("/register_page")
def register_page():
    return render_template("register_front.html")

@app.route("/register", methods=["POST"])
def register():
    username = request.form.get("username")
    password = request.form.get("password")
    confirm = request.form.get("confirm")

    if password != confirm:
        return "Passwords do not match", 400

    # Check if user already exists in DB
    existing = User.query.filter_by(username=username).first()
    if existing:
        return "User already exists", 400

    # Save to DB
    hashed_pw = bcrypt.generate_password_hash(password).decode("utf-8")
    new_user = User(username=username, password_hash=hashed_pw)
    db.session.add(new_user)
    db.session.commit()

    return redirect(url_for("login_page"))

@app.route("/login", methods=["POST"])
def login():
    username = request.form.get("username")
    password = request.form.get("password")

    user = User.query.filter_by(username=username).first()

    if not user or not bcrypt.check_password_hash(user.password_hash, password):
        return "Invalid username or password", 401

    token = create_access_token(identity=username)

    # ✅ Login successful - return token without console output to avoid encoding issues
    return jsonify({"token": token})

@app.route("/profile_front")
def profile_page():
    return render_template("profile_front.html")

@app.route("/profile", methods=["POST"])
@jwt_required()
def save_profile():
    current_user = get_jwt_identity()
    username = request.form.get("username")
    full_name = request.form.get("full_name")
    email = request.form.get("email")
    phone = request.form.get("phone")
    about = request.form.get("about")
    degree = request.form.get("degree")
    cgpa = request.form.get("cgpa")
    major = request.form.get("major")
    skills = request.form.get("skills")
    employed = request.form.get("employed")
    experience = request.form.get("experience")
    certifications = request.form.get("certifications")
    industry_preference = request.form.get("industry_preference")

    # Validate and normalize optional academic inputs (profile now may be personal-only)
    cgpa_float = 0.0
    if cgpa not in (None, ""):
        try:
            cgpa_float = float(cgpa)
            if cgpa_float < 0 or cgpa_float > 10:
                return jsonify({"error": "CGPA must be between 0 and 10"}), 400
        except ValueError:
            return jsonify({"error": "Invalid CGPA format"}), 400

    # optional numeric parsing
    experience_int = None
    if experience not in (None, ""):
        try:
            experience_int = int(experience)
        except ValueError:
            return jsonify({"error": "Experience must be an integer"}), 400

    # Get user from database
    user = User.query.filter_by(username=current_user).first()
    if not user:
        return jsonify({"error": "User not found"}), 404

    # Update username if provided and different
    if username and username.strip() and username.strip() != current_user:
        # Check if new username already exists
        existing_user = User.query.filter_by(username=username.strip()).first()
        if existing_user:
            return jsonify({"error": "Username already exists"}), 400
        user.username = username.strip()

    # Check if profile exists, update or create
    existing_profile = UserProfile.query.filter_by(user_id=user.id).first()
    
    if existing_profile:
        # Update existing profile
        existing_profile.full_name = full_name
        existing_profile.email = email
        existing_profile.phone = phone
        existing_profile.about = about
        existing_profile.degree = (degree or "")
        existing_profile.cgpa = cgpa_float
        existing_profile.major = (major or "")
        existing_profile.skills = (skills or "")
        existing_profile.employed = employed
        existing_profile.experience = experience_int
        existing_profile.certifications = certifications
        existing_profile.industry_preference = industry_preference
        existing_profile.updated_at = db.func.current_timestamp()
        message = "Profile updated successfully!"
    else:
        # Create new profile
        new_profile = UserProfile(
            user_id=user.id,
            full_name=full_name,
            email=email,
            phone=phone,
            about=about,
            degree=(degree or ""),
            cgpa=cgpa_float,
            major=(major or ""),
            skills=(skills or ""),
            employed=employed,
            experience=experience_int,
            certifications=certifications,
            industry_preference=industry_preference
        )
        db.session.add(new_profile)
        message = "Profile saved successfully!"
    
    try:
        db.session.commit()
        return jsonify({
            "msg": message,
            "profile": {
                "degree": degree,
                "cgpa": cgpa_float,
                "major": major,
                "skills": skills,
                "employed": employed,
                "experience": experience_int,
                "certifications": certifications,
                "industry_preference": industry_preference,
                "full_name": full_name,
                "email": email,
                "phone": phone,
                "about": about
            }
        })
    except Exception as e:
        db.session.rollback()
        return jsonify({"error": "Database error occurred"}), 500

@app.route("/get_profile", methods=["GET"])
@jwt_required()
def get_profile():
    current_user = get_jwt_identity()
    
    # Get user and their profile
    user = User.query.filter_by(username=current_user).first()
    if not user:
        return jsonify({"error": "User not found"}), 404
    
    profile = UserProfile.query.filter_by(user_id=user.id).first()
    if not profile:
        return jsonify({"profile": None})
    
    return jsonify({
        "profile": {
            "username": user.username,
            "full_name": profile.full_name,
            "email": profile.email,
            "phone": profile.phone,
            "about": profile.about,
            "degree": profile.degree,
            "cgpa": profile.cgpa,
            "major": profile.major,
            "skills": profile.skills,
            "employed": profile.employed,
            "experience": profile.experience,
            "certifications": profile.certifications,
            "industry_preference": profile.industry_preference
        }
    })

@app.route("/prediction_page")
def prediction_page():
    return render_template("prediction_front.html")

@app.route("/prediction_history")
def prediction_history():
    return render_template("prediction_history.html")

@app.route("/api/prediction_history", methods=["GET"])
@jwt_required()
def get_prediction_history():
    try:
        current_user = get_jwt_identity()
        user = User.query.filter_by(username=current_user).first()
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        # Get all predictions for the current user
        predictions = Prediction.query.filter_by(user_id=user.id).order_by(Prediction.created_at.desc()).all()
        # Found predictions for user
        
        history = []
        for pred in predictions:
            # Use the data that was actually used for this prediction
            history.append({
                'id': pred.id,
                'date': pred.created_at.strftime('%m/%d/%Y, %I:%M:%S %p') if pred.created_at else '',
                'username': pred.username or '',
                'degree': pred.degree or '',
                'major': pred.major or '',
                'cgpa': pred.cgpa or '',
                'skills': pred.skills.split(', ') if pred.skills else [],
                'prediction': pred.job_role,
                'confidence': pred.confidence
            })
        
        return jsonify({'history': history})
    except Exception as e:
        # Error fetching prediction history
        return jsonify({'error': 'Failed to fetch prediction history'}), 500

@app.route("/admin_profiles")
def admin_profiles():
    users = User.query.all()
    profiles = []
    for u in users:
        p = getattr(u, 'profile', None)
        if p:
            latest_pred = Prediction.query.filter_by(user_id=u.id).order_by(Prediction.created_at.desc()).first()
            profiles.append({
                'username': u.username,
                'degree': p.degree,
                'major': p.major,
                'cgpa': p.cgpa,
                'employed': p.employed,
                'experience': p.experience,
                'skills': p.skills,
                'certifications': p.certifications,
                'industry_preference': p.industry_preference,
                'predicted_job_role': latest_pred.job_role if latest_pred else None,
                'updated_at': p.updated_at
            })
    return render_template("admin_profiles.html", profiles=profiles)

@app.route("/dataset_meta", methods=["GET"])
def dataset_meta():
    return jsonify(get_dataset_meta())

@app.route("/predict_from_input", methods=["POST"])
@jwt_required()
def predict_from_input():
    try:
        current_user = get_jwt_identity()
        user = User.query.filter_by(username=current_user).first()
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        data = request.get_json(silent=True) or request.form
        username = (data.get('username') or '').strip()
        
        if not username:
            return jsonify({'error': 'Username is required'}), 400
        
        try:
            cgpa = float((data.get('cgpa') or 0))
        except Exception:
            cgpa = 0.0
        # Parse experience properly (handle ranges like "0-2 years")
        exp_text = data.get('experience', '1.0')
        if isinstance(exp_text, str):
            if '-' in exp_text:
                # Extract first number from range like "0-2 years"
                exp_text = exp_text.split('-')[0].strip()
            try:
                experience = float(exp_text)
            except ValueError:
                experience = 1.0  # Default
        else:
            experience = float(exp_text)
        user_profile = {
            'Degree': (data.get('degree') or '').strip(),
            'Major': (data.get('major') or '').strip(),
            'CGPA': cgpa,
            'Employed': (data.get('employed') or '').strip().lower(),
            'Experience': experience,
            'Skills': (data.get('skills') or '').strip(),
            'Certifications': (data.get('certifications') or '').strip(),
            'Industry Preference': (data.get('industry_preference') or '').strip()
        }
        # Get top 3 predictions using ML model
        print(f"DEBUG: User profile being processed: {user_profile}")
        top_predictions = get_top_3_predictions(user_profile)
        print(f"DEBUG: ML predictions result: {top_predictions}")
        
        if not top_predictions:
            print("DEBUG: ML predictions failed, trying dataset-based")
            top_predictions = get_top_3_predictions_with_dataset(user_profile)
            print(f"DEBUG: Dataset predictions result: {top_predictions}")
            
            if not top_predictions:
                print("DEBUG: Dataset predictions also failed, using fallback")
                top_predictions = get_fallback_predictions()
                print(f"DEBUG: Fallback predictions: {top_predictions}")
        
        # Use the top prediction for database storage
        best_prediction = top_predictions[0]
        
        # Save prediction to database
        try:
            prediction = Prediction(
                user_id=user.id,
                username=username,
                job_role=best_prediction['role'],
                confidence=best_prediction['confidence'],
                degree=user_profile['Degree'],
                major=user_profile['Major'],
                cgpa=user_profile['CGPA'],
                skills=user_profile['Skills'] if user_profile['Skills'] else ''
            )
            db.session.add(prediction)
            db.session.commit()
            # Prediction saved successfully
        except Exception as e:
            # Error saving prediction
            db.session.rollback()
        
        return jsonify({
            'predictions': top_predictions,
            'topPrediction': {
                'jobRole': best_prediction['role'],
                'careerScore': best_prediction['confidence']
            }
        })
    except Exception as e:
        # Error in predict_from_input
        return jsonify({'error': 'Failed to generate prediction'}), 500

@app.route("/generate_predictions", methods=["POST"])
@jwt_required()
def generate_predictions():
    current_user = get_jwt_identity()
    user = User.query.filter_by(username=current_user).first()
    if not user:
        return jsonify({"error": "User not found"}), 404
    profile = UserProfile.query.filter_by(user_id=user.id).first()
    if not profile:
        return jsonify({"error": "Profile not found"}), 404

    # Simple feature engineering to match iris model input shape (4 features)
    # Features: [cgpa_scaled, experience, num_skills, num_certs]
    try:
        cgpa_scaled = float(profile.cgpa)
    except Exception:
        cgpa_scaled = 0.0
    experience_val = int(profile.experience) if profile.experience is not None else 0
    num_skills = len([s for s in (profile.skills or '').split(',') if s.strip()])
    num_certs = len([c for c in (profile.certifications or '').split(',') if c.strip()])

    features = np.array([[cgpa_scaled, experience_val, num_skills, num_certs]])

    # Construct user profile for ML model prediction
    user_profile = {
        'Degree': profile.degree or '',
        'Major': profile.major or '',
        'CGPA': cgpa_scaled,
        'Employed': (profile.employed or '').lower(),
        'Experience': experience_val,
        'Skills': profile.skills or '',
        'Certifications': profile.certifications or '',
        'Industry Preference': profile.industry_preference or ''
    }

    # Get top 3 predictions using ML model
    top_predictions = get_top_3_predictions(user_profile)
    if not top_predictions:
        top_predictions = get_top_3_predictions_with_dataset(user_profile)
        if not top_predictions:
            top_predictions = get_fallback_predictions()
    
    if top_predictions:
        best_prediction = top_predictions[0]
        # save into profile.db
        try:
            db.session.add(Prediction(
                user_id=user.id,
                username=user.username,
                job_role=best_prediction['role'], 
                confidence=best_prediction['confidence'],
                degree=user_profile['Degree'],
                major=user_profile['Major'],
                cgpa=user_profile['CGPA'],
                skills=user_profile['Skills'] if user_profile['Skills'] else ''
            ))
            db.session.commit()
        except Exception:
            db.session.rollback()
        return jsonify({
            "predictions": top_predictions,
            "topPrediction": {
                "jobRole": best_prediction['role'],
                "careerScore": best_prediction['confidence']
            }
        })

    # If no predictions found, return fallback
    return jsonify({
        "predictions": get_fallback_predictions(),
        "topPrediction": {
            "jobRole": "Software Engineer",
            "careerScore": 75
        }
    })

if __name__ == "__main__":
    # ✅ Ensure DB and tables are created and migrate columns if needed
    with app.app_context():
        # Create tables in default DB and in bound DBs (Flask-SQLAlchemy 3.x)
        db.create_all()  # creates tables for all binds
        # lightweight migration for added columns in UserProfile
        try:
            from sqlalchemy import text
            conn = db.engine.connect()
            table = 'user_profile'
            cols = set()
            for row in conn.execute(text(f"PRAGMA table_info({table})")):
                cols.add(row[1])  # column name
            alter_statements = []
            if 'full_name' not in cols:
                alter_statements.append("ALTER TABLE user_profile ADD COLUMN full_name VARCHAR(200)")
            if 'email' not in cols:
                alter_statements.append("ALTER TABLE user_profile ADD COLUMN email VARCHAR(200)")
            if 'phone' not in cols:
                alter_statements.append("ALTER TABLE user_profile ADD COLUMN phone VARCHAR(50)")
            if 'about' not in cols:
                alter_statements.append("ALTER TABLE user_profile ADD COLUMN about TEXT")
            if 'employed' not in cols:
                alter_statements.append("ALTER TABLE user_profile ADD COLUMN employed VARCHAR(20)")
            if 'experience' not in cols:
                alter_statements.append("ALTER TABLE user_profile ADD COLUMN experience INTEGER")
            if 'certifications' not in cols:
                alter_statements.append("ALTER TABLE user_profile ADD COLUMN certifications TEXT")
            if 'industry_preference' not in cols:
                alter_statements.append("ALTER TABLE user_profile ADD COLUMN industry_preference VARCHAR(200)")
            for stmt in alter_statements:
                try:
                    conn.execute(text(stmt))
                except Exception:
                    pass
            conn.close()
        except Exception:
            pass
        
        # Migration for Prediction table
        try:
            from sqlalchemy import text
            conn = db.get_engine(bind='profile').connect()
            table = 'prediction'
            cols = set()
            for row in conn.execute(text(f"PRAGMA table_info({table})")):
                cols.add(row[1])  # column name
            alter_statements = []
            if 'username' not in cols:
                alter_statements.append("ALTER TABLE prediction ADD COLUMN username VARCHAR(100)")
            if 'degree' not in cols:
                alter_statements.append("ALTER TABLE prediction ADD COLUMN degree VARCHAR(100)")
            if 'major' not in cols:
                alter_statements.append("ALTER TABLE prediction ADD COLUMN major VARCHAR(100)")
            if 'cgpa' not in cols:
                alter_statements.append("ALTER TABLE prediction ADD COLUMN cgpa FLOAT")
            if 'skills' not in cols:
                alter_statements.append("ALTER TABLE prediction ADD COLUMN skills TEXT")
            for stmt in alter_statements:
                try:
                    conn.execute(text(stmt))
                except Exception:
                    pass
            conn.close()
        except Exception:
            pass
    app.run(debug=True)