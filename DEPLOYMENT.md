# Cancer Detection Streamlit App - Deployment Guide

This guide explains how to deploy the Cancer Detection Streamlit application.

## 🚀 Quick Start

### Local Development

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model** (if not already done)
   ```bash
   python train_model.py
   ```
   This will create the required model files in `cancer_detection/models/` directory:
   - `knn_model.pkl`
   - `scaler.pkl`
   - `feature_names.pkl`

3. **Run the Streamlit App**
   ```bash
   streamlit run streamlit_app.py
   ```

The app will be available at `http://localhost:8501`

## ☁️ Streamlit Cloud Deployment

### Option 1: Deploy from GitHub

1. **Push your code to GitHub**
   ```bash
   git add .
   git commit -m "Add Streamlit app for cancer detection"
   git push origin main
   ```

2. **Go to [Streamlit Cloud](https://share.streamlit.io/)**
   - Sign in with your GitHub account
   - Click "New app"
   - Select your repository
   - Set the following:
     - **Main file path**: `cancer_detection/streamlit_app.py`
     - **Branch**: `main` (or your default branch)
   - Click "Deploy!"

3. **Important**: Make sure your model files are included in the repository, or train them during deployment

### Option 2: Deploy with Model Training

If you want to train models automatically during deployment, create a setup script:

1. **Create `setup.sh`** (for Unix systems):
   ```bash
   #!/bin/bash
   python cancer_detection/train_model.py
   ```

2. **Update `streamlit_app.py`** to check for models and train if missing

## 📁 Project Structure

```
cancer_detection/
├── streamlit_app.py          # Main Streamlit application
├── train_model.py            # Model training script
├── requirements.txt          # Python dependencies
├── .streamlit/
│   └── config.toml          # Streamlit configuration
├── cancer_detection/
│   ├── data.csv             # Training dataset
│   └── models/              # Trained model files
│       ├── knn_model.pkl
│       ├── scaler.pkl
│       └── feature_names.pkl
└── DEPLOYMENT.md            # This file
```

## 🔧 Configuration

The app is configured via `.streamlit/config.toml`. Key settings:

- **Theme**: Custom color scheme
- **Server**: Headless mode for deployment
- **Browser**: Usage stats disabled

## 📋 Requirements

See `requirements.txt` for all dependencies. Minimum requirements:

- streamlit >= 1.28.0
- pandas >= 2.1.3
- numpy >= 1.26.2
- scikit-learn >= 1.3.2
- joblib >= 1.3.2

## 🔍 Troubleshooting

### Model Not Found Error

If you see "Model Not Found", ensure:
1. Models are trained: `python train_model.py`
2. Model files exist in `cancer_detection/models/` directory
3. Paths in `streamlit_app.py` match your directory structure

### Path Issues on Streamlit Cloud

The app tries multiple path configurations automatically. If models aren't loading:
1. Check the file structure matches what's expected
2. Ensure model files are committed to git
3. Check Streamlit Cloud logs for path errors

## 📝 Notes

- This is a demonstration system for educational purposes
- For actual medical diagnosis, consult healthcare professionals
- The app uses caching (`@st.cache_resource`) to load models efficiently

## 🌐 Alternative Deployment Options

### Docker Deployment

Create a `Dockerfile`:

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "cancer_detection/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:
```bash
docker build -t cancer-detection-app .
docker run -p 8501:8501 cancer-detection-app
```

### Other Platforms

- **Heroku**: Use the Streamlit buildpack
- **AWS EC2**: Run with `streamlit run` as a service
- **Google Cloud Run**: Deploy as a containerized app

