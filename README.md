# Edu2Job Prediction System

A machine learning-based job prediction system that helps students and graduates predict suitable job roles based on their educational background, skills, and experience.

## Features

- **ML-Powered Predictions**: Uses Random Forest classifier with TF-IDF vectorization
- **Multiple Input Types**: Supports degree, major, skills, certifications, and experience
- **User Authentication**: Secure login and registration system
- **Prediction History**: Track and analyze past predictions
- **Interactive Dashboard**: Beautiful charts and analytics
- **Responsive Design**: Works on desktop and mobile devices

## Project Structure

```
Edu2Job-Prediction/
├── ui.py                          # Main Flask application
├── templates/                     # HTML templates
│   ├── login_front.html
│   ├── register_front.html
│   ├── prediction_front.html
│   ├── prediction_history.html
│   ├── profile_front.html
│   └── admin_profiles.html
├── models/                        # ML models and preprocessing
│   ├── backend/artifacts/         # Trained ML models (not in git)
│   └── preprocessing.ipynb      # Model training notebook
├── data/                         # Dataset files
│   └── Dataset.csv
├── requirements.txt              # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/Jivan-Jala/Edu2Job-Prediction.git
cd Edu2Job-Prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Up ML Models

**Important**: The ML model files (`.pkl` files) are not included in this repository due to their large size (>100MB). You need to set them up manually:

1. **Train your own models** using the `models/preprocessing.ipynb` notebook
2. **Or download pre-trained models** and place them in `models/backend/artifacts/`:
   - `job_role_model.pkl` - Main ML model
   - `scaler.pkl` - Feature scaler
   - `degree_encoder.pkl` - Degree label encoder
   - `major_encoder.pkl` - Major label encoder
   - `jobrole_encoder.pkl` - Job role label encoder
   - `skills_vectorizer.pkl` - Skills TF-IDF vectorizer
   - `certs_vectorizer.pkl` - Certifications TF-IDF vectorizer

### 4. Run the Application

```bash
python ui.py
```

The application will be available at `http://localhost:5000`

## Usage

1. **Register/Login**: Create an account or login
2. **Make Predictions**: Enter your educational details, skills, and experience
3. **View Results**: Get top 3 job role predictions with confidence scores
4. **Track History**: View your prediction history and analytics
5. **Admin Panel**: Manage user profiles (admin access required)

## Model Training

To train your own models:

1. Open `models/preprocessing.ipynb` in Jupyter Notebook
2. Run all cells to preprocess data and train models
3. The trained models will be saved in `models/backend/artifacts/`
4. Update the model loading paths in `ui.py` if needed

## Technologies Used

- **Backend**: Flask, SQLAlchemy, JWT
- **ML**: scikit-learn, Random Forest, TF-IDF
- **Frontend**: HTML, CSS, JavaScript, Chart.js
- **Database**: SQLite
- **Authentication**: Flask-JWT-Extended, bcrypt

## API Endpoints

- `POST /register` - User registration
- `POST /login` - User login
- `POST /predict_from_input` - Make job predictions
- `GET /prediction_history` - Get user's prediction history
- `GET /dataset_meta` - Get dataset metadata

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is open source and available under the MIT License.

## Contact

For questions or support, please contact the project maintainer.